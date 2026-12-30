"""
Train one recipe with several random seeds and measure how far the result moves.

One training run is one draw. The seed picks the starting weights, the order of the random
training batches and the dropout masks, so the same settings with a different seed give a
slightly different model. A 0.01 bits-per-character gap between two runs only means
something if it is bigger than that seed-to-seed spread.

This script trains the same settings once per seed (by running train.py), scores every
checkpoint on the full validation split with evaluate.py, and prints each run plus the mean,
the sample standard deviation and the range of bits per character.

Usage:
    # everything after "--" goes to train.py; --seed, --out and --data are set here
    python seeds.py --seeds 1 2 3 --out checkpoints/seeds/cosine -- --config small --lr-schedule cosine --max-iters 5000

    # summarise checkpoints that are already trained (e.g. the same recipe from earlier runs)
    python seeds.py --ckpts checkpoints/seeds/cosine/seed1/ckpt.pt checkpoints/cosine/ckpt.pt

    # score the best-estimated step of each run (ckpt.pt) as well as the last step (final.pt)
    python seeds.py --pick both --ckpts checkpoints/seeds/cosine/seed*/ckpt.pt

    # score each run the way cached sampling and the browser demo read text (evaluate.py --kv-cache)
    python seeds.py --kv-cache --ckpts checkpoints/rope/cosine/seed*/ckpt.pt

    # train two seeds at the same time, each train.py limited to half the CPU cores
    python seeds.py --jobs 2 --seeds 1337 1 --out checkpoints/rope/cosine -- --config small --pos-emb rope --lr-schedule cosine

    # compare a recipe with another one seed by seed (runs and baseline paired by their saved seed)
    python seeds.py --ckpts checkpoints/rope/wd02_cosine/seed*/ckpt.pt --baseline checkpoints/rope/cosine/seed*/ckpt.pt

train.py keeps two checkpoints per run: ckpt.pt, the step whose validation loss looked best on a
small random sample, and final.pt, the weights after the last step. --pick chooses which one is
scored; "both" scores the two and prints how much the choice moved each run. The default is
"final": in every run so far where the two differed, the last step was the better model, and
scoring it keeps the noisy pick out of the comparison. A run trained before final.pt existed only
has ckpt.pt, so that is scored instead, with a note.

Seeds that finished training are not trained again unless --retrain is given, and a seed that
was cut off part-way carries on from its last evaluation (train.py --resume), so an interrupted
sweep can be restarted with the same command.

--jobs N trains up to N seeds at once. On a CPU a small model can't keep every core busy, so
two runs side by side with one thread each finish sooner than the same two runs one after the
other with two threads each. Each train.py gets its share of the cores through OMP_NUM_THREADS
(--threads sets it by hand), its lines are printed with a "[seed N]" tag so the two streams can
be told apart, and its log file is written without the tag, exactly as a run on its own. If one
seed fails, the others still finish before the error is raised.
"""

import argparse
import math
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

from data import DEFAULT_PATH, load_dataset, pick_device, split_text
from evaluate import evaluate_text, load_checkpoint
from train import RESUME_FILE

ROOT = os.path.dirname(os.path.abspath(__file__))
# train.py arguments this script sets itself, so they must not be passed after "--"
RESERVED = ("--seed", "--out", "--data", "--resume", "--stop-at")

# With --jobs, several threads print train.py output at once; one line at a time keeps lines whole.
_print_lock = threading.Lock()


def say(text: str, end: str = "\n") -> None:
    """print() that never interleaves with another seed's line."""
    with _print_lock:
        print(text, end=end, flush=True)


def available_cpus() -> int:
    """CPU cores this process may run on (fewer than os.cpu_count() inside a limited container)."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def threads_per_job(jobs: int, cpus: int) -> int:
    """Split the cores evenly between jobs running at once, at least one thread each."""
    return max(1, cpus // jobs)


def spread(values: list[float]) -> dict:
    """Mean, sample standard deviation (n - 1 in the denominator) and range of values.

    The standard deviation needs at least two runs; with one it is None.
    """
    n = len(values)
    if n == 0:
        raise ValueError("need at least one value")
    mean = sum(values) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else None
    return {"n": n, "mean": mean, "std": std, "min": min(values), "max": max(values)}


def train_seed(seed: int, out_dir: str, train_args: list[str], data: str, retrain: bool = False,
               threads: int | None = None, tag: bool = False) -> str:
    """Run train.py with this seed into out_dir and return the checkpoint path.

    train.py's output is printed as it arrives and also saved to out_dir/train_log.txt.
    threads, if given, caps the threads PyTorch uses in that train.py (OMP_NUM_THREADS and
    MKL_NUM_THREADS); None leaves the environment as it is. tag=True starts every printed line
    with "[seed N] ", for when several seeds print at once; the log file never gets the tag.

    A run is finished when final.pt exists. train.py writes ckpt.pt at the very first
    evaluation, so ckpt.pt alone doesn't mean the run is done: if resume.pt is there too, the run
    was cut off and is continued from it, and its log is appended to. ckpt.pt with neither file
    is a run from before train.py kept the last step, which is used as it is.
    """
    ckpt = os.path.join(out_dir, "ckpt.pt")
    resume = os.path.join(out_dir, RESUME_FILE)
    finished = os.path.exists(os.path.join(out_dir, "final.pt")) or (
        os.path.exists(ckpt) and not os.path.exists(resume))
    if finished and not retrain:
        say(f"seed {seed}: {ckpt} already exists, not training it again")
        return ckpt
    resuming = os.path.exists(resume) and not retrain
    os.makedirs(out_dir, exist_ok=True)
    cmd = [sys.executable, "-u", os.path.join(ROOT, "train.py"), *train_args,
           "--seed", str(seed), "--out", out_dir, "--data", data]
    if not retrain:
        cmd.append("--resume")  # carries on from resume.pt if a run was cut off, else starts at step 0
    env = None  # None: train.py inherits this process's environment unchanged
    if threads is not None:
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    prefix = f"[seed {seed}] " if tag else ""
    say(f"seed {seed}: {'resuming the interrupted run: ' if resuming else ''}{' '.join(cmd[2:])}")
    with open(os.path.join(out_dir, "train_log.txt"), "a" if resuming else "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in proc.stdout:
            say(prefix + line, end="")
            log.write(line)
        if proc.wait() != 0:
            raise RuntimeError(f"train.py failed for seed {seed} (exit code {proc.returncode})")
    return ckpt


def train_seeds(seeds: list[int], out: str, train_args: list[str], data: str, retrain: bool = False,
                jobs: int = 1, threads: int | None = None) -> list[str]:
    """Train every seed into out/seed<N>/, up to `jobs` at a time, and return their checkpoint paths.

    The paths come back in the order the seeds were given, whichever run finishes first. With
    jobs=1 the seeds run one after the other, exactly as before --jobs existed. With more, each
    train.py runs in its own process (a thread here only copies its output), so the runs really
    are in parallel. Every run is waited for before a failure is raised, so a seed that breaks
    doesn't kill a sweep that has been going for twenty minutes; the finished seeds are skipped
    when the same command is run again.
    """
    dirs = [os.path.join(out, f"seed{s}") for s in seeds]
    if jobs == 1:
        return [train_seed(s, d, train_args, data, retrain, threads) for s, d in zip(seeds, dirs)]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(train_seed, s, d, train_args, data, retrain, threads, True)
                   for s, d in zip(seeds, dirs)]
    # leaving the "with" block waited for every run
    errors = [f.exception() for f in futures if f.exception() is not None]
    if errors:
        raise RuntimeError("; ".join(str(e) for e in errors))
    return [f.result() for f in futures]


def score(paths: list[str], val_text: str, device: str, stride: int | None = None,
          kv_cache: bool = False) -> list[dict]:
    """Bits per character of each checkpoint on val_text, plus the run details it saved.

    kv_cache=True scores each one token at a time through its key/value cache (see
    evaluate.cached_nll), so a rotary model is scored with the sliding window the demo writes
    with. It is not batched, so it takes a few minutes per checkpoint on a CPU.
    """
    runs = []
    for path in paths:
        model, tok = load_checkpoint(path, device)
        r = evaluate_text(model, tok, val_text, stride, kv_cache=kv_cache)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        runs.append({
            "path": path,
            "seed": saved.get("seed"),   # checkpoints from before this script don't store it
            "step": saved.get("step"),   # the step these weights are from
            **r,
        })
    return runs


def report(runs: list[dict]) -> str:
    """Markdown table of the runs, then the spread of bits per character and loss per token."""
    lines = ["| Checkpoint | Seed | Step | Loss/token | Bits/char |", "|---|---|---|---|---|"]
    for r in runs:
        seed = "?" if r["seed"] is None else r["seed"]
        lines.append(f"| `{r['path']}` | {seed} | {r['step']} | {r['loss']:.4f} | {r['bits_per_char']:.3f} |")
    lines.append("")
    for key, name, digits in (("bits_per_char", "bits/char", 3), ("loss", "loss/token", 4)):
        s = spread([r[key] for r in runs])
        std = "n/a (one run)" if s["std"] is None else f"{s['std']:.{digits}f}"
        lines.append(
            f"{name} over {s['n']} run{'s' if s['n'] > 1 else ''}: mean {s['mean']:.{digits}f} | std {std} | "
            f"range {s['min']:.{digits}f} - {s['max']:.{digits}f} ({s['max'] - s['min']:.{digits}f})"
        )
    return "\n".join(lines)


def final_path(ckpt: str) -> str:
    """The final.pt that train.py writes next to ckpt.pt (the weights after the last step)."""
    path = os.path.join(os.path.dirname(ckpt), "final.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no final.pt next to {ckpt}; it was trained before train.py kept the last step, "
            f"so --pick both can't compare it (--pick best scores its ckpt.pt)"
        )
    return path


def final_or_ckpt(ckpt: str) -> str:
    """final.pt next to ckpt if there is one, else ckpt itself (a run from before final.pt existed)."""
    try:
        return final_path(ckpt)
    except FileNotFoundError:
        print(f"note: no final.pt next to {ckpt} (trained before train.py kept the last step), scoring it instead")
        return ckpt


def compare(best: list[dict], final: list[dict]) -> str:
    """Markdown table of best-estimated step against last step for each run, then the paired difference.

    The two lists hold the same runs in the same order. A negative difference means the last
    step scores fewer bits per character than the step train.py picked.
    """
    lines = ["| Run | Seed | Picked step | Bits/char (picked) | Bits/char (last step) | Last - picked |",
             "|---|---|---|---|---|---|"]
    diffs = []
    for b, f in zip(best, final, strict=True):
        d = f["bits_per_char"] - b["bits_per_char"]
        diffs.append(d)
        seed = "?" if b["seed"] is None else b["seed"]
        lines.append(f"| `{os.path.dirname(b['path']) or '.'}` | {seed} | {b['step']} | {b['bits_per_char']:.3f} | "
                     f"{f['bits_per_char']:.3f} | {d:+.3f} |")
    s = spread(diffs)
    std = "n/a (one run)" if s["std"] is None else f"{s['std']:.3f}"
    better = sum(d < 0 for d in diffs)
    same = sum(b["step"] == f["step"] for b, f in zip(best, final))
    lines += ["", f"last - picked over {s['n']} run{'s' if s['n'] > 1 else ''}: mean {s['mean']:+.3f} | std {std} | "
                  f"last step better in {better}, picked step better in {s['n'] - better - same}, "
                  f"the same step in {same}"]
    return "\n".join(lines)


def against(baseline: list[dict], runs: list[dict]) -> str:
    """Markdown table pairing each run with the baseline run of the same seed, then the paired difference.

    Two recipes that build the same model and are trained with the same seed start from the same
    weights and see the same batches and dropout masks in the same order, so part of what makes
    one seed land higher than another can be shared by the pair. The question \"is the new recipe
    better?\" is then answered directly by the difference within each pair: its mean, its spread,
    its standard error (std / sqrt(n), how far the mean would likely move with other seeds) and
    how many seeds it was better on. The baseline's own seed-to-seed std is printed next to it for
    scale; pairing helps most when that is large compared with the spread of the differences.

    Runs are matched by the seed saved in their checkpoint. A seed found on only one side is
    named and left out. A negative difference means the runs score fewer bits per character
    than the baseline.
    """
    def by_seed(side: list[dict], name: str) -> dict:
        found = {}
        for r in side:
            if r["seed"] is None:
                raise ValueError(f"{r['path']} stores no seed (trained before seeds.py), so it can't be paired")
            if r["seed"] in found:
                raise ValueError(f"seed {r['seed']} is in the {name} twice")
            found[r["seed"]] = r
        return found

    base, new = by_seed(baseline, "baseline"), by_seed(runs, "runs")
    seeds = [s for s in new if s in base]  # in the order the runs were given
    if not seeds:
        raise ValueError(f"no seed is in both: runs have {sorted(new)}, the baseline has {sorted(base)}")

    lines = ["| Seed | Baseline | Bits/char (baseline) | Run | Bits/char (run) | Run - baseline |",
             "|---|---|---|---|---|---|"]
    diffs = []
    for s in seeds:
        b, r = base[s], new[s]
        d = r["bits_per_char"] - b["bits_per_char"]
        diffs.append(d)
        lines.append(f"| {s} | `{os.path.dirname(b['path']) or '.'}` | {b['bits_per_char']:.3f} | "
                     f"`{os.path.dirname(r['path']) or '.'}` | {r['bits_per_char']:.3f} | {d:+.3f} |")

    d = spread(diffs)
    lower = sum(x < 0 for x in diffs)
    higher = sum(x > 0 for x in diffs)
    if d["std"] is None:
        detail = "std n/a (one pair)"
    else:
        # standard error of the mean difference: how far the mean would move with other seeds
        detail = f"std {d['std']:.3f} | standard error {d['std'] / math.sqrt(d['n']):.3f}"
    lines += ["", f"run - baseline over {d['n']} seed{'s' if d['n'] > 1 else ''}: mean {d['mean']:+.3f} | {detail} | "
                  f"run lower in {lower}, higher in {higher}, equal in {d['n'] - lower - higher}"]
    base_spread = spread([base[s]["bits_per_char"] for s in seeds])
    if base_spread["std"] is not None:
        lines.append(f"for scale, the baseline's own seed-to-seed std over these seeds is {base_spread['std']:.3f}")
    left_out = [s for s in new if s not in base] + [s for s in base if s not in new]
    if left_out:
        lines.append(f"left out, no partner on the other side: seed{'s' if len(left_out) > 1 else ''} "
                     f"{', '.join(str(s) for s in left_out)}")
    return "\n".join(lines)


def main():
    argv = sys.argv[1:]
    # Everything after a bare "--" is passed through to train.py untouched.
    train_args = argv[argv.index("--") + 1 :] if "--" in argv else []
    own_args = argv[: argv.index("--")] if "--" in argv else argv

    p = argparse.ArgumentParser(description="Seed-to-seed spread of bits per character for one training recipe.")
    p.add_argument("--seeds", type=int, nargs="+", help="train once per seed (train.py's default seed is 1337)")
    p.add_argument("--out", default="checkpoints/seeds", help="seed N trains into <out>/seed<N>/")
    p.add_argument("--ckpts", nargs="+", default=[], help="already-trained checkpoints to include")
    p.add_argument("--retrain", action="store_true", help="train a seed again even if its checkpoint exists")
    p.add_argument("--data", default=DEFAULT_PATH, help="text to train on and validate with")
    p.add_argument("--stride", type=int, default=None, help="evaluate.py window step (default: block_size)")
    p.add_argument("--device", default="auto", help="device for scoring (train.py has its own --device)")
    p.add_argument("--pick", choices=["final", "best", "both"], default="final",
                   help="score final.pt (last step, the default), ckpt.pt (best estimated val loss) or both")
    p.add_argument("--kv-cache", action="store_true",
                   help="score one token at a time through the key/value cache, the way sample.py --kv-cache "
                        "and the browser demo read text (evaluate.py --kv-cache); slow, a few minutes a run")
    p.add_argument("--jobs", type=int, default=1,
                   help="train up to this many seeds at once, each in its own train.py (default 1, one after another)")
    p.add_argument("--threads", type=int, default=None,
                   help="threads per train.py (OMP_NUM_THREADS); default with --jobs: the CPU cores divided "
                        "between the jobs, without: whatever the environment says")
    p.add_argument("--baseline", nargs="+", default=[],
                   help="checkpoints of another recipe to compare against, seed by seed; scored the same way "
                        "as the runs, then paired with them by the seed each checkpoint saved")
    args = p.parse_args(own_args)
    if args.jobs < 1:
        p.error("--jobs must be at least 1")
    if args.threads is not None and args.threads < 1:
        p.error("--threads must be at least 1")
    if args.stride is not None and args.stride < 1:
        p.error("--stride must be at least 1")
    if args.seeds:
        if any(s < 0 for s in args.seeds):
            p.error("seeds must be non-negative")
        if len(set(args.seeds)) != len(args.seeds):
            p.error("give each seed once: the same seed trains into the same folder")
    if args.kv_cache and args.stride is not None:
        p.error("--kv-cache decides each prediction's context itself, so it can't be combined with --stride")
    if args.baseline and args.pick == "both":
        p.error("--baseline pairs one score per run; use --pick final or --pick best")

    if not args.seeds and not args.ckpts:
        p.error("give --seeds to train, --ckpts to summarise, or both")
    for a in train_args:
        if a.split("=")[0] in RESERVED:
            p.error(f"{a.split('=')[0]} is set by seeds.py; pass it before the '--' instead")

    seeds = args.seeds or []
    jobs = min(args.jobs, max(1, len(seeds)))  # no point in more jobs than seeds
    threads = args.threads
    if threads is None and jobs > 1:
        threads = threads_per_job(jobs, available_cpus())
    if jobs > 1:
        print(f"training {len(seeds)} seeds, {jobs} at a time, {threads} thread{'s' if threads > 1 else ''} each")
    paths = train_seeds(seeds, args.out, train_args, args.data, args.retrain, jobs, threads)
    paths += args.ckpts

    if args.pick == "final":
        finals = [final_or_ckpt(path) for path in paths]
    elif args.pick == "both":
        finals = [final_path(path) for path in paths]  # comparing needs both files for every run
    _, val_text = split_text(load_dataset(args.data))  # the same characters train.py validates on
    device = pick_device(args.device)
    how = " through the key/value cache" if args.kv_cache else ""
    print(f"\nscoring {len(paths)} run(s) on the validation split ({len(val_text):,} characters){how}\n")
    if args.pick in ("best", "final"):
        runs = score(paths if args.pick == "best" else finals, val_text, device, args.stride, args.kv_cache)
        print(report(runs))
        if args.baseline:
            # the baseline is scored exactly like the runs: same step choice, stride and cache
            base_paths = args.baseline if args.pick == "best" else [final_or_ckpt(b) for b in args.baseline]
            base = score(base_paths, val_text, device, args.stride, args.kv_cache)
            print("\nBaseline:\n")
            print(report(base))
            print("\nRuns against the baseline, seed by seed:\n")
            print(against(base, runs))
    else:
        best = score(paths, val_text, device, args.stride, args.kv_cache)
        final = score(finals, val_text, device, args.stride, args.kv_cache)
        print("Best estimated step (ckpt.pt):\n")
        print(report(best))
        print("\nLast step (final.pt):\n")
        print(report(final))
        print("\nPicked step against last step:\n")
        print(compare(best, final))


if __name__ == "__main__":
    main()
