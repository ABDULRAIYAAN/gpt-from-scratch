import os
import statistics
import subprocess
import sys

import pytest
import torch

import seeds
from seeds import against, compare, final_path, report, spread, threads_per_job, train_seed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "checkpoints", "ckpt.pt")

# train.py settings for a run that takes a second or two
TINY_TRAIN = [
    "--config", "small", "--device", "cpu", "--max-iters", "4", "--eval-interval", "2",
    "--eval-iters", "2", "--batch-size", "4", "--block-size", "8", "--n-embd", "16",
    "--n-head", "2", "--n-layer", "1",
]


def tiny_text(tmp_path):
    data = tmp_path / "tiny.txt"
    data.write_text("To be, or not to be, that is the question.\n" * 40, encoding="utf-8")
    return data


def run(args, cwd, script="seeds.py"):
    return subprocess.run([sys.executable, os.path.join(ROOT, script), *args],
                          capture_output=True, text=True, cwd=cwd, timeout=300)


def test_spread_matches_the_statistics_module():
    values = [2.273, 2.281, 2.266, 2.290]
    s = spread(values)
    assert s["n"] == 4
    assert s["mean"] == pytest.approx(statistics.mean(values))
    assert s["std"] == pytest.approx(statistics.stdev(values))  # sample std, n - 1
    assert (s["min"], s["max"]) == (2.266, 2.290)


def test_spread_of_one_run_has_no_std_and_of_none_is_an_error():
    assert spread([2.3]) == {"n": 1, "mean": 2.3, "std": None, "min": 2.3, "max": 2.3}
    with pytest.raises(ValueError):
        spread([])


def test_report_lists_every_run_and_the_summary():
    runs = [
        {"path": "a/ckpt.pt", "seed": 1, "step": 5000, "loss": 1.5, "bits_per_char": 2.20},
        {"path": "b/ckpt.pt", "seed": None, "step": 4500, "loss": 1.6, "bits_per_char": 2.30},
    ]
    text = report(runs)
    assert "| `a/ckpt.pt` | 1 | 5000 | 1.5000 | 2.200 |" in text
    assert "| `b/ckpt.pt` | ? | 4500 | 1.6000 | 2.300 |" in text  # old checkpoints store no seed
    assert "bits/char over 2 runs: mean 2.250 | std 0.071 | range 2.200 - 2.300 (0.100)" in text
    assert "loss/token over 2 runs: mean 1.5500" in text
    assert "std n/a (one run)" in report(runs[:1])


def test_the_same_seed_trains_the_same_model_and_a_new_seed_does_not(tmp_path):
    # The whole point of comparing seeds: the seed must be the only thing that changes a run.
    data = tiny_text(tmp_path)
    for name, seed in (("a", 7), ("b", 7), ("c", 8)):
        result = run([*TINY_TRAIN, "--data", str(data), "--out", str(tmp_path / name), "--seed", str(seed)],
                     tmp_path, script="train.py")
        assert result.returncode == 0, result.stderr
    a, b, c = (torch.load(tmp_path / n / "ckpt.pt", map_location="cpu", weights_only=False) for n in "abc")
    assert a["seed"] == 7 and c["seed"] == 8
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert not all(torch.equal(a["model"][k], c["model"][k]) for k in a["model"])


def test_seeds_trains_each_seed_scores_it_and_resumes(tmp_path):
    data = tiny_text(tmp_path)
    out = tmp_path / "sweep"
    result = run(["--seeds", "3", "4", "--out", str(out), "--data", str(data), "--device", "cpu",
                  "--", *TINY_TRAIN], tmp_path)
    assert result.returncode == 0, result.stderr
    for seed in (3, 4):
        ckpt = torch.load(out / f"seed{seed}" / "ckpt.pt", map_location="cpu", weights_only=False)
        assert ckpt["seed"] == seed
        log = (out / f"seed{seed}" / "train_log.txt").read_text(encoding="utf-8")
        assert "done in" in log and "best val loss" in log
        assert f"| {seed} |" in result.stdout
    assert "bits/char over 2 runs: mean" in result.stdout

    # Running the same command again reuses the checkpoints instead of training again.
    mtime = os.path.getmtime(out / "seed3" / "ckpt.pt")
    again = run(["--seeds", "3", "--out", str(out), "--data", str(data), "--device", "cpu",
                 "--", *TINY_TRAIN], tmp_path)
    assert again.returncode == 0, again.stderr
    assert "already exists, not training it again" in again.stdout
    assert os.path.getmtime(out / "seed3" / "ckpt.pt") == mtime


def test_seeds_refuses_train_args_it_sets_itself(tmp_path):
    for bad in (["--seed", "5"], ["--out=elsewhere"], ["--data", "x.txt"]):
        result = run(["--seeds", "1", "--", *TINY_TRAIN, *bad], tmp_path)
        assert result.returncode != 0
        assert "is set by seeds.py" in result.stderr
    assert run([], tmp_path).returncode != 0  # nothing to train or score


def test_seeds_summarises_the_committed_checkpoint(tmp_path):
    # --ckpts alone trains nothing; the committed checkpoint predates the seed field.
    data = os.path.join(ROOT, "data", "input.txt")
    if not os.path.exists(data):
        pytest.skip("Tiny Shakespeare not downloaded")
    result = run(["--ckpts", CKPT, "--device", "cpu"], tmp_path)
    assert result.returncode == 0, result.stderr
    # --pick final is the default; this run has no final.pt, so its ckpt.pt is scored, with a note.
    assert "note: no final.pt next to" in result.stdout
    assert "| ? | " in result.stdout
    assert "| 2.327 |" in result.stdout  # the README's number for this checkpoint
    assert "bits/char over 1 run: mean 2.327 | std n/a (one run)" in result.stdout


def test_compare_pairs_each_run_with_its_last_step():
    best = [
        {"path": "a/ckpt.pt", "seed": 1, "step": 4500, "bits_per_char": 2.283},
        {"path": "b/ckpt.pt", "seed": 2, "step": 5000, "bits_per_char": 2.264},
        {"path": "c/ckpt.pt", "seed": None, "step": 4000, "bits_per_char": 2.300},
    ]
    final = [
        {"path": "a/final.pt", "seed": 1, "step": 5000, "bits_per_char": 2.275},
        {"path": "b/final.pt", "seed": 2, "step": 5000, "bits_per_char": 2.264},
        {"path": "c/final.pt", "seed": None, "step": 5000, "bits_per_char": 2.304},
    ]
    text = compare(best, final)
    assert "| `a` | 1 | 4500 | 2.283 | 2.275 | -0.008 |" in text
    assert "| `b` | 2 | 5000 | 2.264 | 2.264 | +0.000 |" in text
    assert "| `c` | ? | 4000 | 2.300 | 2.304 | +0.004 |" in text
    diffs = [-0.008, 0.0, 0.004]
    assert f"mean {statistics.mean(diffs):+.3f} | std {statistics.stdev(diffs):.3f}" in text
    assert "last step better in 1, picked step better in 1, the same step in 1" in text
    with pytest.raises(ValueError):
        compare(best, final[:2])  # the two lists must be the same runs


def test_final_path_needs_a_final_checkpoint(tmp_path):
    (tmp_path / "ckpt.pt").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="--pick both can't compare it"):
        final_path(str(tmp_path / "ckpt.pt"))
    (tmp_path / "final.pt").write_bytes(b"")
    assert final_path(str(tmp_path / "ckpt.pt")) == str(tmp_path / "final.pt")
    with pytest.raises(FileNotFoundError):
        final_path(CKPT)  # the committed checkpoint was trained before final.pt existed


def test_seeds_scores_the_last_step_too(tmp_path):
    data = tiny_text(tmp_path)
    out = tmp_path / "sweep"
    result = run(["--seeds", "5", "6", "--out", str(out), "--data", str(data), "--device", "cpu",
                  "--pick", "both", "--", *TINY_TRAIN], tmp_path)
    assert result.returncode == 0, result.stderr
    assert "Best estimated step (ckpt.pt)" in result.stdout and "Last step (final.pt)" in result.stdout
    for seed in (5, 6):
        assert f"seed{seed}/final.pt` | {seed} | 4 |" in result.stdout  # TINY_TRAIN runs 4 steps
    assert "last - picked over 2 runs: mean" in result.stdout

    final_only = run(["--ckpts", str(out / "seed5" / "ckpt.pt"), "--data", str(data), "--device", "cpu",
                      "--pick", "final"], tmp_path)
    assert final_only.returncode == 0, final_only.stderr
    assert "seed5/final.pt` | 5 | 4 |" in final_only.stdout and "ckpt.pt`" not in final_only.stdout


def test_the_default_pick_is_the_last_step(tmp_path):
    data = tiny_text(tmp_path)
    out = tmp_path / "sweep"
    result = run(["--seeds", "9", "--out", str(out), "--data", str(data), "--device", "cpu",
                  "--", *TINY_TRAIN], tmp_path)
    assert result.returncode == 0, result.stderr
    table = result.stdout[result.stdout.index("| Checkpoint |"):]
    assert "seed9/final.pt` | 9 | 4 |" in table and "ckpt.pt`" not in table
    # --pick both still refuses a run with no final.pt, as there is nothing to compare it with.
    (out / "seed9" / "final.pt").unlink()
    both = run(["--ckpts", str(out / "seed9" / "ckpt.pt"), "--data", str(data), "--device", "cpu",
                "--pick", "both"], tmp_path)
    assert both.returncode != 0 and "--pick both can't compare it" in both.stderr


def test_seeds_can_score_through_the_key_value_cache(tmp_path):
    # A rotary run scored with --kv-cache gives exactly evaluate.py's cached number, which differs
    # from the default windowed score because the validation text is longer than the 8-token window.
    from data import split_text
    from evaluate import evaluate_text, load_checkpoint

    data = tiny_text(tmp_path)
    out = tmp_path / "sweep"
    result = run(["--seeds", "3", "--out", str(out), "--data", str(data), "--device", "cpu", "--kv-cache",
                  "--", *TINY_TRAIN, "--pos-emb", "rope"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert "through the key/value cache" in result.stdout

    model, tok = load_checkpoint(str(out / "seed3" / "final.pt"), "cpu")
    _, val_text = split_text(data.read_text(encoding="utf-8"))
    cached = evaluate_text(model, tok, val_text, kv_cache=True)
    windowed = evaluate_text(model, tok, val_text)
    assert f"seed3/final.pt` | 3 | 4 | {cached['loss']:.4f} | {cached['bits_per_char']:.3f} |" in result.stdout
    # so the check above really tells the two apart
    assert f"{cached['loss']:.4f}" != f"{windowed['loss']:.4f}"

    refused = run(["--ckpts", str(out / "seed3" / "ckpt.pt"), "--data", str(data), "--kv-cache",
                   "--stride", "4"], tmp_path)
    assert refused.returncode != 0 and "can't be combined with --stride" in refused.stderr


def test_threads_per_job_splits_the_cores_and_never_gives_zero():
    assert threads_per_job(2, 2) == 1
    assert threads_per_job(2, 8) == 4
    assert threads_per_job(3, 8) == 2   # rounds down, so the jobs never ask for more cores than there are
    assert threads_per_job(4, 2) == 1   # more jobs than cores still gets one thread each


class FakeTrain:
    """Stands in for subprocess.Popen: records the environment and prints two lines."""
    envs = []

    def __init__(self, cmd, stdout, stderr, text, env):
        FakeTrain.envs.append(env)
        self.stdout = iter(["step 0 | loss 4.17\n", "done\n"])
        self.returncode = 0

    def wait(self):
        return 0


def test_train_seed_sets_threads_and_tags_lines_but_not_the_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(seeds.subprocess, "Popen", FakeTrain)
    FakeTrain.envs = []
    train_seed(5, str(tmp_path / "a"), [], "x.txt", threads=1, tag=True)
    train_seed(6, str(tmp_path / "b"), [], "x.txt")  # the default: nothing changed
    tagged_env, plain_env = FakeTrain.envs
    assert tagged_env["OMP_NUM_THREADS"] == "1" and tagged_env["MKL_NUM_THREADS"] == "1"
    assert plain_env is None  # inherits the environment exactly as before --jobs existed
    out = capsys.readouterr().out
    assert "[seed 5] step 0 | loss 4.17\n[seed 5] done\n" in out
    assert "\nstep 0 | loss 4.17\ndone\n" in out  # seed 6, untagged
    assert (tmp_path / "a" / "train_log.txt").read_text(encoding="utf-8") == "step 0 | loss 4.17\ndone\n"


def test_seeds_in_parallel_train_exactly_the_same_models(tmp_path):
    # --jobs only changes when each run happens, not what it trains: with the same thread count,
    # two seeds side by side give bit for bit the weights they get one after the other.
    data = tiny_text(tmp_path)
    one = run(["--seeds", "3", "4", "--threads", "1", "--out", str(tmp_path / "one"), "--data", str(data),
               "--device", "cpu", "--", *TINY_TRAIN], tmp_path)
    two = run(["--seeds", "3", "4", "--jobs", "2", "--threads", "1", "--out", str(tmp_path / "two"),
               "--data", str(data), "--device", "cpu", "--", *TINY_TRAIN], tmp_path)
    assert one.returncode == 0, one.stderr
    assert two.returncode == 0, two.stderr
    assert "training 2 seeds, 2 at a time, 1 thread each" in two.stdout
    for seed in (3, 4):
        assert f"[seed {seed}] done in" in two.stdout
        a, b = (torch.load(tmp_path / d / f"seed{seed}" / "final.pt", map_location="cpu", weights_only=False)
                for d in ("one", "two"))
        assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
        log = (tmp_path / "two" / f"seed{seed}" / "train_log.txt").read_text(encoding="utf-8")
        assert "done in" in log and "[seed" not in log
    # the summary lists the seeds in the order they were given, whichever finished first
    rows = [line for line in two.stdout.splitlines() if line.startswith("| `")]
    assert "seed3" in rows[0] and "seed4" in rows[1]


def test_a_failed_seed_lets_the_others_finish(tmp_path):
    # A broken resume file makes seed 3 fail; seed 4, running beside it, still trains to the end.
    data = tiny_text(tmp_path)
    out = tmp_path / "sweep"
    (out / "seed3").mkdir(parents=True)
    (out / "seed3" / "resume.pt").write_bytes(b"not a checkpoint")
    result = run(["--seeds", "3", "4", "--jobs", "2", "--threads", "1", "--out", str(out), "--data", str(data),
                  "--device", "cpu", "--", *TINY_TRAIN], tmp_path)
    assert result.returncode != 0
    assert "train.py failed for seed 3" in result.stderr
    assert (out / "seed4" / "final.pt").exists()


def test_seeds_refuses_bad_jobs_threads_and_repeated_seeds(tmp_path):
    for bad, message in (
        (["--jobs", "0"], "--jobs must be at least 1"),
        (["--jobs", "-1"], "--jobs must be at least 1"),
        (["--threads", "0"], "--threads must be at least 1"),
        (["--stride", "0"], "--stride must be at least 1"),
        (["--seeds", "-1"], "seeds must be non-negative"),
        (["--seeds", "1", "1"], "give each seed once"),
        (["--ckpts", "dummy.pt", "--pick", "invalid"], "invalid choice"),
    ):
        args = bad if ("--seeds" in bad or "--ckpts" in bad) else ["--seeds", "1", *bad]
        result = run(args, tmp_path)
        assert result.returncode != 0
        assert message in result.stderr


def test_against_pairs_runs_with_the_baseline_by_seed():
    baseline = [
        {"path": "base/seed1/final.pt", "seed": 1, "step": 5000, "bits_per_char": 2.236},
        {"path": "base/seed1337/final.pt", "seed": 1337, "step": 5000, "bits_per_char": 2.237},
        {"path": "base/seed2/final.pt", "seed": 2, "step": 5000, "bits_per_char": 2.250},
        {"path": "base/seed7/final.pt", "seed": 7, "step": 5000, "bits_per_char": 2.240},
    ]
    runs = [  # a different order from the baseline, and seed 9 has no partner
        {"path": "new/seed1337/final.pt", "seed": 1337, "step": 5000, "bits_per_char": 2.222},
        {"path": "new/seed1/final.pt", "seed": 1, "step": 5000, "bits_per_char": 2.226},
        {"path": "new/seed2/final.pt", "seed": 2, "step": 5000, "bits_per_char": 2.250},
        {"path": "new/seed9/final.pt", "seed": 9, "step": 5000, "bits_per_char": 2.100},
    ]
    text = against(baseline, runs)
    rows = [line for line in text.splitlines() if line.startswith("| 1")  or line.startswith("| 2")]
    assert rows == [
        "| 1337 | `base/seed1337` | 2.237 | `new/seed1337` | 2.222 | -0.015 |",
        "| 1 | `base/seed1` | 2.236 | `new/seed1` | 2.226 | -0.010 |",
        "| 2 | `base/seed2` | 2.250 | `new/seed2` | 2.250 | +0.000 |",
    ]
    diffs = [2.222 - 2.237, 2.226 - 2.236, 0.0]
    se = statistics.stdev(diffs) / len(diffs) ** 0.5
    assert (f"run - baseline over 3 seeds: mean {statistics.mean(diffs):+.3f} | std {statistics.stdev(diffs):.3f} | "
            f"standard error {se:.3f} | run lower in 2, higher in 0, equal in 1") in text
    # the baseline's spread is over the paired seeds only, not seed 7
    assert f"seed-to-seed std over these seeds is {statistics.stdev([2.237, 2.236, 2.250]):.3f}" in text
    assert "left out, no partner on the other side: seeds 9, 7" in text


def test_against_with_one_pair_and_bad_seeds():
    one = [{"path": "a/final.pt", "seed": 3, "step": 4, "bits_per_char": 2.30}]
    other = [{"path": "b/final.pt", "seed": 3, "step": 4, "bits_per_char": 2.31}]
    text = against(one, other)
    assert "over 1 seed: mean +0.010 | std n/a (one pair) | run lower in 0, higher in 1, equal in 0" in text
    assert "for scale" not in text and "left out" not in text
    with pytest.raises(ValueError, match="stores no seed"):
        against(one, [{**other[0], "seed": None}])
    with pytest.raises(ValueError, match="seed 3 is in the runs twice"):
        against(one, other * 2)
    with pytest.raises(ValueError, match="no seed is in both"):
        against(one, [{**other[0], "seed": 4}])


def test_seeds_compares_two_recipes_seed_by_seed(tmp_path):
    data = tiny_text(tmp_path)
    for name, extra in (("base", []), ("wd", ["--weight-decay", "0.2"])):
        result = run(["--seeds", "5", "6", "--out", str(tmp_path / name), "--data", str(data), "--device", "cpu",
                      "--", *TINY_TRAIN, *extra], tmp_path)
        assert result.returncode == 0, result.stderr
    # the same seed starts both recipes from the same weights, so their first evaluation matches
    for seed in (5, 6):
        first = [(tmp_path / name / f"seed{seed}" / "train_log.txt").read_text().split("step     0 |")[1].split("\n")[0]
                 for name in ("base", "wd")]
        assert first[0] == first[1]

    base = [str(tmp_path / "base" / f"seed{s}" / "ckpt.pt") for s in (5, 6)]
    wd = [str(tmp_path / "wd" / f"seed{s}" / "ckpt.pt") for s in (5, 6)]
    result = run(["--ckpts", *wd, "--baseline", *base, "--data", str(data), "--device", "cpu"], tmp_path)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "Baseline:" in out and "Runs against the baseline, seed by seed:" in out
    for seed in (5, 6):  # both sides scored at the last step, like the runs
        assert f"| {seed} | `{tmp_path / 'base' / f'seed{seed}'}` |" in out
        assert f"base/seed{seed}/final.pt` | {seed} | 4 |" in out
    assert "run - baseline over 2 seeds: mean" in out

    # a recipe against itself differs by exactly nothing
    same = run(["--ckpts", *base, "--baseline", *reversed(base), "--data", str(data), "--device", "cpu"], tmp_path)
    assert same.returncode == 0, same.stderr
    assert "mean +0.000 | std 0.000 | standard error 0.000 | run lower in 0, higher in 0, equal in 2" in same.stdout

    refused = run(["--ckpts", *wd, "--baseline", *base, "--pick", "both"], tmp_path)
    assert refused.returncode != 0 and "--baseline pairs one score per run" in refused.stderr
