"""
Train the GPT on a text file (Tiny Shakespeare by default).

Usage:
    python train.py                      # full model from the video (use a GPU)
    python train.py --config small       # small model that trains on a laptop CPU
    python train.py --data my_text.txt   # train on your own text
    python train.py --config small --tokenizer bpe --bpe-vocab-size 512   # subword tokens
    python train.py --max-iters 2000 --device cuda
    python train.py --config small --lr-schedule cosine --grad-clip 1.0   # warmup, cosine decay, clipping
    python train.py --config small --tie-weights                          # one matrix for embedding and output
    python train.py --config small --pos-emb rope                         # rotary position embeddings
    python train.py --config small --weight-decay 0.1                     # decay weight matrices only
    python train.py --config small --weight-decay 0.1 --decay-all         # ... or every parameter
    python train.py --config full --out checkpoints/full --resume         # continue an interrupted run
    python train.py --config small --ema 0.99 0.999                       # also keep averages of the weights

Two checkpoints are written to --out: ckpt.pt holds the step with the best estimated validation
loss, final.pt the weights after the last step. When training ends, both are scored on the whole
validation split (the same exact number evaluate.py prints), and the score is saved in each
checkpoint under "val_full". --no-full-eval skips that, e.g. for a very large validation text.

--ema DECAY [DECAY ...] also keeps an exponential moving average of the weights for each decay,
updated after every step, and saves it at the end as ema-DECAY.pt (scored on the full split too).
The average is plain arithmetic on the weights, so it doesn't change the run: final.pt, ckpt.pt
and the sample come out exactly as they would without --ema.

At every evaluation before the last, train.py also writes resume.pt: the weights, the AdamW
state, the random number generators and the step it got to. If a run is cut off (a Colab session
disconnecting, a laptop going to sleep), the same command with --resume carries on from the
last evaluation. On a CPU it ends with exactly the weights an uninterrupted run would have (on a
GPU, some kernels aren't bit-for-bit deterministic, so it is the same run but not always the same
bits). resume.pt is deleted once the last step is trained.
"""

import argparse
import copy
import hashlib
import math
import os
import time
from dataclasses import asdict

import torch

from data import DEFAULT_PATH, get_batch, load_dataset, pick_device, split_text
from evaluate import evaluate_text
from model import GPT, GPTConfig, POS_EMBS, paired_init_
from tokenizer import BPETokenizer, CharTokenizer, load_tokenizer

RESUME_FILE = "resume.pt"

# Two presets. "full" matches the hyperparameters in the video (~10.8M params).
PRESETS = {
    "full": dict(
        batch_size=64, block_size=256, n_embd=384, n_head=6, n_layer=6, dropout=0.2,
        max_iters=5000, eval_interval=500, eval_iters=200, learning_rate=3e-4,
    ),
    "small": dict(
        batch_size=32, block_size=64, n_embd=128, n_head=4, n_layer=4, dropout=0.1,
        max_iters=3000, eval_interval=250, eval_iters=50, learning_rate=1e-3,
    ),
}


def parse_args():
    p = argparse.ArgumentParser(description="Train a GPT from scratch.")
    p.add_argument("--config", choices=PRESETS.keys(), default="full")
    p.add_argument("--data", default=DEFAULT_PATH, help="path to a UTF-8 text file")
    p.add_argument("--out", default="checkpoints", help="directory for ckpt.pt and samples")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--tokenizer", choices=["char", "bpe"], default="char",
                   help="char: one token per character; bpe: byte-pair encoding learned from the data")
    p.add_argument("--bpe-vocab-size", type=int, default=512, help="vocabulary size for --tokenizer bpe")
    p.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant",
                   help="constant: the same learning rate every step; cosine: linear warmup, then cosine decay")
    p.add_argument("--warmup-iters", type=int, default=100,
                   help="steps of linear warmup for --lr-schedule cosine")
    p.add_argument("--min-lr", type=float, default=None,
                   help="learning rate at the last step for --lr-schedule cosine (default: learning rate / 10)")
    p.add_argument("--grad-clip", type=float, default=0.0,
                   help="clip the gradient's global norm to this value before each step (0 = off)")
    p.add_argument("--weight-decay", type=float, default=None,
                   help="AdamW weight decay on the weight matrices only, with biases and LayerNorm left alone "
                        "(default: PyTorch's 0.01 on every parameter, how the committed checkpoints were trained)")
    p.add_argument("--decay-all", action="store_true",
                   help="with --weight-decay, decay every parameter by that amount, biases and LayerNorm included "
                        "(one group, like the default), to tell the amount of decay apart from which parameters get it")
    p.add_argument("--tie-weights", action="store_true",
                   help="share one matrix between the token embedding and the output layer")
    p.add_argument("--pos-emb", choices=list(POS_EMBS), default="learned",
                   help="learned: a table of position vectors added to the input (the default); "
                        "rope: rotary embeddings, which rotate queries and keys by position in every layer")
    p.add_argument("--n-kv-head", type=int, default=None,
                   help="key/value heads for grouped-query attention, each shared by n_head / n_kv_head query "
                        "heads (1 is multi-query attention); default: one per query head")
    p.add_argument("--paired-init", action="store_true",
                   help="draw each starting weight from its own generator seeded by --seed and the weight's name, "
                        "then reseed, so runs of different shapes (e.g. --n-kv-head) on one seed share every weight "
                        "they have in common, every batch and every dropout mask")
    p.add_argument("--ema", type=float, nargs="+", default=None, metavar="DECAY",
                   help="also keep an exponential moving average of the weights with each of these decays "
                        "(e.g. 0.99 0.999), saved as ema-DECAY.pt next to final.pt; it draws no random numbers, "
                        "so the run trains exactly the weights it would without it")
    p.add_argument("--no-full-eval", action="store_true",
                   help="don't score ckpt.pt and final.pt on the whole validation split at the end")
    p.add_argument("--resume", action="store_true",
                   help=f"continue from {RESUME_FILE} in --out if there is one (else start from step 0)")
    p.add_argument("--stop-at", type=int, default=None,
                   help=f"stop at the first evaluation at or after this step, leaving {RESUME_FILE} to --resume from")
    # Any preset value can be overridden from the command line.
    for k, v in PRESETS["full"].items():
        p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=None)
    return p.parse_args()


def get_lr(it, max_iters, learning_rate, schedule="constant", warmup_iters=100, min_lr=None):
    """Learning rate for training step `it` (0 .. max_iters - 1).

    "constant" returns learning_rate every step, which is how the committed checkpoint was trained.
    "cosine" ramps up linearly over the first warmup_iters steps (from learning_rate / warmup_iters
    to learning_rate), then follows half a cosine down to min_lr at the last step:

        lr = min_lr + 0.5 * (1 + cos(pi * progress)) * (learning_rate - min_lr)

    where progress goes from 0 just after warmup to 1 at step max_iters - 1. Warmup keeps the
    first, largest updates from the randomly initialised model small while AdamW's running averages
    settle; the decay takes smaller steps near the end, so the weights settle into a minimum
    instead of bouncing around it.
    """
    if schedule == "constant":
        return learning_rate
    if schedule != "cosine":
        raise ValueError(f"unknown learning-rate schedule {schedule!r}")
    if min_lr is None:
        min_lr = learning_rate / 10
    if it < warmup_iters:
        return learning_rate * (it + 1) / warmup_iters
    decay_steps = max(1, max_iters - 1 - warmup_iters)
    progress = min(1.0, (it - warmup_iters) / decay_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (learning_rate - min_lr)


def decay_groups(model) -> tuple[list, list]:
    """Split the parameters into the ones weight decay should shrink and the ones it shouldn't.

    Decayed: every parameter with 2 or more dimensions, which here means the Linear weights
    (C, C), (3C, C), (4C, C), (C, 4C), (vocab, C) and the embedding tables (vocab, C) and
    (block_size, C). These are the matrices that mix features, and pulling them a little towards
    zero every step keeps any one of them from growing large to fit the training text.

    Not decayed: the 1-D parameters, i.e. every bias (n,) and the LayerNorm gains and shifts (C,).
    A LayerNorm gain of 1 means "keep the normalised value as it is", so decaying it towards 0
    would fight the normalisation instead of regularising anything, and biases only shift a
    layer's output, so they can't overfit the way a matrix can. This is the split nanoGPT and
    GPT-2 use.

    named_parameters() lists a tied embedding/output matrix once, so it isn't counted twice.
    """
    decay, no_decay = [], []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (decay if param.dim() >= 2 else no_decay).append(param)
    return decay, no_decay


def make_optimizer(model, learning_rate: float, weight_decay: float | None = None, decay_all: bool = False):
    """AdamW for `model`.

    weight_decay=None keeps the original setup: one parameter group and PyTorch's default decay
    of 0.01 on every parameter, LayerNorm and biases included. Every committed checkpoint and
    every result so far was trained that way, so the default doesn't change them.

    With a weight_decay value there are two groups: the weight matrices decayed by that amount
    and the biases and LayerNorm parameters not decayed at all (see decay_groups). AdamW's
    decay is decoupled from the gradient: every step multiplies each decayed weight by
    (1 - lr * weight_decay) and then applies the usual Adam update, so with the cosine schedule
    the shrinking is strongest at the peak rate and fades as the rate decays.

    decay_all=True puts every parameter back in one group, decayed by weight_decay, the same shape
    as the default but with a chosen amount. It exists to split the two things --weight-decay 0.1
    changes at once: how much decay (0.01 -> 0.1) and which parameters get it (all -> matrices).
    weight_decay=0.01 with decay_all is exactly the default optimizer.
    """
    if decay_all and weight_decay is None:
        raise ValueError("decay_all needs a weight_decay amount (the default already decays every parameter by 0.01)")
    if weight_decay is None:
        return torch.optim.AdamW(model.parameters(), lr=learning_rate)
    if decay_all:
        return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    decay, no_decay = decay_groups(model)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=learning_rate,
    )


@torch.no_grad()
def estimate_loss(model, splits, cfg, device):
    """Average loss over many batches, so the number we print is not noisy."""
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(cfg["eval_iters"])
        for k in range(cfg["eval_iters"]):
            X, Y = get_batch(data, cfg["block_size"], cfg["batch_size"], device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def full_validation(model, model_cfg, tok, val_text, out_dir, best_step, last_step, device):
    """Score final.pt and ckpt.pt on every token of val_text and save the score in each file.

    The losses printed during training are estimates over eval_iters random batches, too noisy to
    tell apart two steps a few thousandths of a nat apart, which is how ckpt.pt sometimes keeps an
    earlier step than the last one. evaluate_text scores each validation token exactly once with
    back-to-back block_size windows, so this is the same exact number `python evaluate.py` gives,
    without a separate run. `model` holds the last step's weights; the picked step is loaded back
    from ckpt.pt only when it is a different step.

    Each checkpoint gets a "val_full" entry: {"loss", "bits_per_char", "chars", "stride"}.
    Returns {"final": ..., "best": ...} with the step and the evaluate_text result for each.
    """
    final = {"step": last_step, **evaluate_text(model, tok, val_text)}
    if best_step == last_step:
        best = final  # the same weights, so the same score
    else:
        # A copy rather than GPT(model_cfg): building a new model would draw its random initial
        # weights and move the random state on, which would change the sample written after this.
        picked = copy.deepcopy(model)
        picked.load_state_dict(torch.load(os.path.join(out_dir, "ckpt.pt"), map_location=device)["model"])
        best = {"step": best_step, **evaluate_text(picked, tok, val_text)}
    for name, r in (("final.pt", final), ("ckpt.pt", best)):
        path = os.path.join(out_dir, name)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["val_full"] = {
            "loss": r["loss"],                    # nats per token
            "bits_per_char": r["bits_per_char"],  # comparable across tokenizers
            "chars": r["chars"],
            "stride": model_cfg.block_size,       # evaluate.py's default window step
        }
        torch.save(ckpt, path)
    return {"final": final, "best": best}


def check_ema_decays(decays) -> list[float]:
    """The --ema decays, checked: each strictly between 0 and 1, no repeats, in the order given."""
    if decays is None:
        return []
    for d in decays:
        if not 0.0 < d < 1.0:
            raise ValueError(f"an EMA decay must be strictly between 0 and 1, got {d:g}")
    if len(set(decays)) != len(decays):
        raise ValueError(f"EMA decays must not repeat, got {' '.join(f'{d:g}' for d in decays)}")
    return list(decays)


def ema_filename(decay: float) -> str:
    """Where the average with this decay is saved: ema-0.999.pt for 0.999."""
    return f"ema-{decay:g}.pt"


def ema_beta(decay: float, n: int) -> float:
    """How much of the running average to keep at optimiser step n (1, 2, ...).

    The exponential moving average after n steps is meant to be

        avg_n = sum_{k=1..n} (1 - d) * d^(n-k) * w_k  /  (1 - d^n)

    where w_k are the weights after step k and d is the decay: the newest step weighs most and
    each older one d times less, so the average covers roughly the last 1 / (1 - d) steps (100
    for 0.99, 1,000 for 0.999). Dividing by (1 - d^n), which is what the weights add up to, is
    Adam's bias correction: without it a fresh average would be pulled towards zero (or towards
    the random starting weights, if it started from them). Written as an update of the average
    itself, avg_n = beta * avg_{n-1} + (1 - beta) * w_n with

        beta = d * (1 - d^(n-1)) / (1 - d^n)

    which is 0 at the first step (the average starts as the first step's weights) and rises
    towards d as n grows.
    """
    if n < 1:
        raise ValueError(f"EMA steps count from 1, got {n}")
    return decay * (1.0 - decay ** (n - 1)) / (1.0 - decay ** n)


@torch.no_grad()
def update_ema(ema_model, model, decay: float, n: int):
    """Fold the weights after optimiser step n into ema_model's running average, in place.

    Every parameter, (vocab, C) embedding down to (C,) LayerNorm gain, is averaged the same way:
    ema = beta * ema + (1 - beta) * w, i.e. lerp towards w by (1 - beta). named_parameters()
    lists a tied embedding/output matrix once, and ema_model, a deepcopy, ties its own the same
    way, so it is averaged once too. Plain arithmetic, no random numbers.
    """
    weight = 1.0 - ema_beta(decay, n)
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p.detach(), weight)


def ema_validation(ema_models, tok, val_text, out_dir, final_result):
    """Score every ema-DECAY.pt on the whole validation split and save the score in each file.

    The same evaluate_text as full_validation, so the numbers line up with final.pt's. Returns
    [{"decay", "loss", "bits_per_char", "chars", "vs_final"}] in the order of the decays, where
    vs_final is the average's bits per character minus the last step's (negative: it helped).
    """
    results = []
    for decay, ema_model in ema_models.items():
        r = evaluate_text(ema_model, tok, val_text)
        path = os.path.join(out_dir, ema_filename(decay))
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["val_full"] = {"loss": r["loss"], "bits_per_char": r["bits_per_char"], "chars": r["chars"],
                            "stride": ema_model.config.block_size}
        torch.save(ckpt, path)
        results.append({"decay": decay, **r, "vs_final": r["bits_per_char"] - final_result["bits_per_char"]})
    return results


def ema_validation_line(r) -> str:
    """One line for the training log per average: its exact score and how it compares with the last step."""
    return (f"EMA {r['decay']:g} ({ema_filename(r['decay'])}): {r['bits_per_char']:.3f} bits/char "
            f"(loss {r['loss']:.4f}) | EMA - last step {r['vs_final']:+.4f}")


def full_validation_line(full, n_chars):
    """One line for the training log: the exact validation score of the last and the picked step."""
    f, b = full["final"], full["best"]
    line = (f"full validation split ({n_chars:,} chars): last step {f['step']} "
            f"{f['bits_per_char']:.3f} bits/char (loss {f['loss']:.4f})")
    if b["step"] == f["step"]:
        return line + " | ckpt.pt is the same step"
    return line + (f" | picked step {b['step']} {b['bits_per_char']:.3f} bits/char (loss {b['loss']:.4f})"
                   f" | last - picked {f['bits_per_char'] - b['bits_per_char']:+.3f}")


def training_settings(args, cfg, text: str) -> dict:
    """Everything that decides what a run trains, so a resumed run can check it is the same run.

    The text is compared by a hash rather than by --data, so the file can move (e.g. into a
    Colab session's working directory) as long as its contents don't change.
    """
    return {
        **cfg,  # the preset with any overrides: model size, batch, steps, eval interval, peak lr
        "tokenizer": args.tokenizer,
        "bpe_vocab_size": args.bpe_vocab_size if args.tokenizer == "bpe" else None,
        "lr_schedule": args.lr_schedule,
        "warmup_iters": args.warmup_iters,
        "min_lr": args.min_lr,
        "grad_clip": args.grad_clip,
        "weight_decay": args.weight_decay,  # None in resume files from before --weight-decay, the same default
        "decay_all": args.decay_all,
        "tie_weights": args.tie_weights,
        "pos_emb": args.pos_emb,
        "n_kv_head": args.n_kv_head,
        "paired_init": args.paired_init,
        "ema": check_ema_decays(args.ema) or None,  # the averages resume.pt carries
        "seed": args.seed,
        "data_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def settings_mismatch(saved: dict, now: dict) -> list[str]:
    """One line per setting that differs between the interrupted run and this command."""
    if "pos_emb" in now:
        saved = {"pos_emb": "learned", **saved}  # resume files written before --pos-emb existed used learned positions
    if "decay_all" in now:
        saved = {"decay_all": False, **saved}  # and ones from before --decay-all decayed matrices only (or used the default)
    if "n_kv_head" in now:
        saved = {"n_kv_head": None, **saved}  # and ones from before --n-kv-head gave every query head its own keys
    if "paired_init" in now:
        saved = {"paired_init": False, **saved}  # and ones from before --paired-init used the ordinary init
    if "ema" in now:
        saved = {"ema": None, **saved}  # and ones from before --ema kept no average
    return [f"  {k}: {saved.get(k)!r} in {RESUME_FILE}, {now.get(k)!r} now"
            for k in sorted(set(saved) | set(now)) if saved.get(k) != now.get(k)]


def rng_state(device: str) -> dict:
    """The random generators that training draws from: batches, dropout masks, eval batches."""
    state = {"cpu": torch.get_rng_state()}
    if device == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()  # dropout on the GPU uses its own generator
    elif device == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def set_rng_state(state: dict, device: str):
    torch.set_rng_state(state["cpu"])
    if device == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
    elif device == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"])


def main():
    args = parse_args()
    cfg = dict(PRESETS[args.config])
    for k in cfg:
        override = getattr(args, k)
        if override is not None:
            cfg[k] = override
    if args.n_kv_head is not None and (args.n_kv_head < 1 or cfg["n_head"] % args.n_kv_head != 0):
        raise SystemExit(f"--n-kv-head must be a positive divisor of n_head ({cfg['n_head']}), got {args.n_kv_head}")
    try:
        ema_decays = check_ema_decays(args.ema)
    except ValueError as e:
        raise SystemExit(f"--ema: {e}")

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)

    # ---- data ----
    text = load_dataset(args.data)
    # Split the text itself (first 90% train, last 10% validation) before tokenizing, so every
    # tokenizer is validated on exactly the same characters and evaluate.py can compare them.
    # For characters this is the same split as before; BPE merges are learned from train text only.
    train_text, val_text = split_text(text)
    settings = training_settings(args, cfg, text)
    resume_path = os.path.join(args.out, RESUME_FILE)
    resume = None
    if args.resume and os.path.exists(resume_path):
        resume = torch.load(resume_path, map_location="cpu", weights_only=False)
        diff = settings_mismatch(resume["settings"], settings)
        if diff:
            raise SystemExit(f"--resume: {resume_path} is from a run with different settings:\n" + "\n".join(diff)
                             + "\nrun the original command again with --resume, or train without --resume to start over")
    elif args.resume:
        print(f"no {resume_path} to resume from, starting from step 0")
    elif os.path.exists(resume_path):
        print(f"note: starting from step 0 and replacing {resume_path} (pass --resume to continue it instead)")

    if resume is not None:
        tok = load_tokenizer(resume)  # the merges it learned, instead of learning them again
    elif args.tokenizer == "bpe":
        print(f"learning {args.bpe_vocab_size - 256} BPE merges ...")
        tok = BPETokenizer.train(train_text, args.bpe_vocab_size)
    else:
        tok = CharTokenizer.from_text(text)
    splits = {
        "train": torch.tensor(tok.encode(train_text), dtype=torch.long),
        "val": torch.tensor(tok.encode(val_text), dtype=torch.long),
    }
    n_tokens = len(splits["train"]) + len(splits["val"])
    print(
        f"dataset: {len(text):,} chars -> {n_tokens:,} tokens ({len(text) / n_tokens:.2f} chars/token) | "
        f"vocab size: {tok.vocab_size} | tokenizer: {args.tokenizer} | device: {device}"
    )

    # ---- model ----
    model_cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=cfg["block_size"],
        n_embd=cfg["n_embd"],
        n_head=cfg["n_head"],
        n_layer=cfg["n_layer"],
        dropout=cfg["dropout"],
        tie_weights=args.tie_weights,
        pos_emb=args.pos_emb,
        n_kv_head=args.n_kv_head,
    )
    model = GPT(model_cfg)
    if args.paired_init:
        # Every weight from a generator of its own, keyed by its name, so a model of another shape
        # (fewer key/value heads, say) starts from the same weights wherever the two have the same
        # weight. Then reseed: building the model drew a shape-dependent amount from the global
        # generator, and after this every batch, dropout mask and eval batch is drawn the same way
        # whatever the model's shape, so two paired runs differ only by what the shapes change.
        paired_init_(model, args.seed)
        torch.manual_seed(args.seed)
    model = model.to(device)
    print(
        f"model: {model.num_params() / 1e6:.2f}M parameters | config: {args.config}"
        + (" | embedding and output weights tied" if args.tie_weights else "")
        + (" | rotary position embeddings" if args.pos_emb == "rope" else "")
        + (f" | {model_cfg.kv_heads} key/value head{'s' if model_cfg.kv_heads > 1 else ''} for "
           f"{model_cfg.n_head} query heads" if args.n_kv_head is not None else "")
        + (" | paired init" if args.paired_init else "")
    )
    if ema_decays:
        print("weight averages (EMA): " + ", ".join(
            f"decay {d:g} (about the last {1 / (1 - d):,.0f} steps) -> {ema_filename(d)}" for d in ema_decays))
    print(f"random-guess loss would be ln({tok.vocab_size}) = {math.log(tok.vocab_size):.4f}")

    if args.decay_all and args.weight_decay is None:
        raise SystemExit("--decay-all needs --weight-decay (without it every parameter is already decayed by 0.01)")
    optimizer = make_optimizer(model, cfg["learning_rate"], args.weight_decay, args.decay_all)
    if args.decay_all:
        print(f"weight decay: {args.weight_decay:g} on all {model.num_params():,} parameters, "
              f"biases and LayerNorm included")
    elif args.weight_decay is not None:
        decay, no_decay = decay_groups(model)
        print(f"weight decay: {args.weight_decay:g} on {sum(p.numel() for p in decay):,} weight-matrix parameters, "
              f"none on {sum(p.numel() for p in no_decay):,} bias and LayerNorm parameters")
    schedule = dict(schedule=args.lr_schedule, warmup_iters=args.warmup_iters, min_lr=args.min_lr)
    if args.lr_schedule != "constant" or args.grad_clip > 0:
        print(
            f"lr schedule: {args.lr_schedule} (peak {cfg['learning_rate']:g}"
            + (f", {args.warmup_iters} warmup steps, final {get_lr(cfg['max_iters'] - 1, cfg['max_iters'], cfg['learning_rate'], **schedule):g}"
               if args.lr_schedule == "cosine" else "")
            + f") | grad clip: {args.grad_clip if args.grad_clip > 0 else 'off'}"
        )

    start_it = 0
    if resume is not None:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])  # AdamW's running averages and step counts
        start_it = resume["step"]
        print(f"resuming from step {start_it} of {cfg['max_iters']} "
              f"({resume['elapsed'] / 60:.1f} min trained so far, {resume_path})")

    # One averaged copy of the model per decay. deepcopy, not GPT(model_cfg), so building it draws
    # no random numbers; after the first step update_ema makes it the first step's weights anyway.
    ema_models = {}
    for d in ema_decays:
        ema_models[d] = copy.deepcopy(model).eval()
        ema_models[d].requires_grad_(False)
        if resume is not None:
            ema_models[d].load_state_dict(resume["ema"][f"{d:g}"])

    # ---- training loop ----
    if device == "cuda":
        hardware = torch.cuda.get_device_name()
    elif device == "cpu":
        hardware = f"{os.cpu_count()}-core CPU"
    else:
        hardware = device.upper()

    def save_checkpoint(path, step, val_loss, elapsed, weights=None, ema_decay=None):
        """weights: the model to save, the one being trained unless given (an EMA copy)."""
        torch.save(
            {
                "model": (weights if weights is not None else model).state_dict(),
                "model_config": asdict(model_cfg),
                "tokenizer": tok.state(),
                # the character list on its own too, as checkpoints from before BPE support stored it
                **({"chars": tok.chars} if args.tokenizer == "char" else {}),
                "step": step,
                "val_loss": val_loss,       # the estimated val loss at this step
                "history": history,
                # how long and where it trained, for the browser demo's spec table
                "max_iters": cfg["max_iters"],
                "minutes": elapsed / 60,
                "hardware": hardware,
                # the optimisation settings, so runs with different schedules can be told apart
                "learning_rate": cfg["learning_rate"],
                "lr_schedule": args.lr_schedule,
                "warmup_iters": args.warmup_iters if args.lr_schedule == "cosine" else 0,
                "grad_clip": args.grad_clip,
                "weight_decay": args.weight_decay,  # None: PyTorch's 0.01 on every parameter
                "decay_all": args.decay_all,        # True: weight_decay on biases and LayerNorm too
                # the random seed, so seeds.py can tell repeat runs of one recipe apart
                "seed": args.seed,
                "paired_init": args.paired_init,  # True: starting weights keyed by name (--paired-init)
                "ema_decay": ema_decay,  # None: the trained weights; a decay: their moving average (--ema)
            },
            path,
        )

    def save_resume_state(step, elapsed):
        """Everything the loop needs to carry on from `step` (an eval step, not trained yet).

        It is saved right after the eval and the ckpt.pt save, so the random state here is the
        one the training step at `step` starts from. Written to a temporary file and renamed, so a
        run cut off mid-save leaves the previous resume.pt intact.
        """
        tmp = resume_path + ".tmp"
        torch.save(
            {
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": rng_state(device),
                "best_val": best_val,
                "best_step": best_step,
                "history": history,
                "elapsed": elapsed,
                "settings": settings,
                "tokenizer": tok.state(),
                # the running averages, keyed by decay as text ("0.999"); the step count they need
                # for bias correction is `step` itself
                **({"ema": {f"{d:g}": m.state_dict() for d, m in ema_models.items()}} if ema_models else {}),
            },
            tmp,
        )
        os.replace(tmp, resume_path)

    best_val = float("inf")
    best_step = 0
    history = []
    if resume is not None:
        best_val, best_step, history = resume["best_val"], resume["best_step"], resume["history"]
        # Last of all, so nothing between here and the first step draws random numbers.
        set_rng_state(resume["rng"], device)
    grad_norms = []  # global gradient norm (before clipping) of each step since the last eval
    t0 = time.time() - (resume["elapsed"] if resume is not None else 0.0)
    for it in range(start_it, cfg["max_iters"] + 1):
        # The eval at the step it resumes from already ran (and is in history) before the cut-off.
        is_eval = it % cfg["eval_interval"] == 0 or it == cfg["max_iters"]
        if is_eval and not (resume is not None and it == start_it):
            if ema_models and it == cfg["max_iters"]:
                before_eval = rng_state(device)  # so the averages can be estimated on the very same batches
            losses = estimate_loss(model, splits, cfg, device)
            elapsed = time.time() - t0
            extra = ""
            if args.lr_schedule != "constant" and it > 0:
                extra = f" | lr {optimizer.param_groups[0]['lr']:.2e}"  # the rate the last step used
            if grad_norms:
                extra += f" | grad norm {sum(grad_norms) / len(grad_norms):.2f}"
            print(
                f"step {it:5d} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | {elapsed / 60:.1f} min{extra}"
            )
            history.append({"step": it, **losses})
            grad_norms = []
            if losses["val"] < best_val:
                best_val = losses["val"]
                best_step = it
                save_checkpoint(os.path.join(args.out, "ckpt.pt"), it, best_val, elapsed)
            if it == cfg["max_iters"]:
                # Also keep the weights from the last step. ckpt.pt is picked by an estimate of the
                # validation loss over eval_iters random batches, which can't reliably tell apart
                # two evals 0.005 nats apart, so it sometimes keeps an earlier step. With a decaying
                # learning rate the last step should be the better model; evaluate.py can score
                # both on the whole validation split (seeds.py --pick both does it for a sweep).
                save_checkpoint(os.path.join(args.out, "final.pt"), it, losses["val"], elapsed)
                if ema_models:
                    # Estimate each average on the batches the last step was just estimated on, then
                    # put the random state back, so the sample written after training is unchanged.
                    after_eval = rng_state(device)
                    for d, ema_model in ema_models.items():
                        set_rng_state(before_eval, device)
                        ema_losses = estimate_loss(ema_model, splits, cfg, device)
                        print(f"EMA {d:g}: train loss {ema_losses['train']:.4f} | val loss {ema_losses['val']:.4f} "
                              f"(the same batches as step {it})")
                        save_checkpoint(os.path.join(args.out, ema_filename(d)), it, ema_losses["val"], elapsed,
                                        weights=ema_model, ema_decay=d)
                    set_rng_state(after_eval, device)
                break
            save_resume_state(it, elapsed)
            if args.stop_at is not None and it >= args.stop_at:
                print(f"stopping at step {it} as asked; carry on with the same command and --resume")
                return

        for group in optimizer.param_groups:
            group["lr"] = get_lr(it, cfg["max_iters"], cfg["learning_rate"], **schedule)
        xb, yb = get_batch(splits["train"], cfg["block_size"], cfg["batch_size"], device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            # Rescale every gradient by the same factor so their combined L2 norm (all parameters
            # flattened into one vector) is at most grad_clip; the direction is unchanged.
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        else:
            norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(p.grad) for p in model.parameters() if p.grad is not None])
            )
        grad_norms.append(norm.item())
        optimizer.step()
        for d, ema_model in ema_models.items():
            update_ema(ema_model, model, d, it + 1)  # it + 1 optimiser steps taken so far

    if os.path.exists(resume_path):
        os.remove(resume_path)  # the run is complete; ckpt.pt and final.pt are what's left to use
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min | best val loss {best_val:.4f} (step {best_step})")
    print(f"checkpoint saved to {os.path.join(args.out, 'ckpt.pt')} | last step saved to {os.path.join(args.out, 'final.pt')}")

    # ---- score both checkpoints on the whole validation split ----
    if not args.no_full_eval:
        full = full_validation(model, model_cfg, tok, val_text, args.out, best_step, cfg["max_iters"], device)
        print(full_validation_line(full, len(val_text)))
        for r in ema_validation(ema_models, tok, val_text, args.out, full["final"]):
            print(ema_validation_line(r))

    # ---- sample from the trained model ----
    model.eval()
    start = tok.encode("\n") if "\n" in text else [0]  # start of a new line when the text has one
    context = torch.tensor([start], dtype=torch.long, device=device)
    sample = tok.decode(model.generate(context, max_new_tokens=1000)[0].tolist())
    with open(os.path.join(args.out, "sample.txt"), "w", encoding="utf-8") as f:
        f.write(sample)
    print("\n--- sample ---")
    print(sample[:600])


if __name__ == "__main__":
    main()
