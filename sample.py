"""
Generate text from a trained checkpoint (by default checkpoints/rope.pt, the committed
rotary-position model; checkpoints/ckpt.pt is the learned-position model it replaced).

Usage:
    python sample.py
    python sample.py --prompt "ROMEO:" --tokens 500 --temperature 0.8
    python sample.py --tokens 5000 --kv-cache    # faster: reuse keys and values between steps
    python sample.py --top-p 0.9                 # nucleus sampling: drop the unlikely tail each step
    python sample.py --ckpt checkpoints/ckpt.pt  # the learned-position model
"""

import argparse
import os

import torch

from data import pick_device
from model import GPT, GPTConfig, check_top_p
from tokenizer import load_tokenizer


def validate_args(args):
    check_top_p(args.top_p)
    if args.temperature < 0:
        raise ValueError(f"temperature must be non-negative, got {args.temperature}")
    if args.tokens < 0:
        raise ValueError(f"tokens must be non-negative, got {args.tokens}")
    if args.num_samples < 1:
        raise ValueError(f"num_samples must be at least 1, got {args.num_samples}")
    if args.top_k is not None and args.top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {args.top_k}")
    if args.seed is not None and args.seed < 0:
        raise ValueError(f"seed must be non-negative, got {args.seed}")
    if not os.path.isfile(args.ckpt):
        raise ValueError(f"checkpoint not found: {args.ckpt}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Sample from a trained GPT.")
    p.add_argument("--ckpt", default="checkpoints/rope.pt")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=1.0,
                   help="temperature for sampling; 0 = greedy (argmax), <1 = safer, >1 = wilder")
    p.add_argument("--top-k", type=int, default=None, help="sample only from the k most likely tokens")
    p.add_argument("--top-p", type=float, default=None,
                   help="nucleus sampling: only the most likely tokens that together hold this much probability, e.g. 0.9")
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--kv-cache", action="store_true",
                   help="reuse keys and values between steps; once the window fills, a rotary model slides "
                        "it one token along and a learned-position model drops back to the newest half")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    try:
        validate_args(args)
    except ValueError as e:
        p.error(str(e))
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = pick_device(args.device)

    ckpt = torch.load(args.ckpt, map_location=device)
    tok = load_tokenizer(ckpt)
    model = GPT(GPTConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded checkpoint from step {ckpt['step']} (val loss {ckpt['val_loss']:.4f})\n")

    idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
    for i in range(args.num_samples):
        out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k,
                             top_p=args.top_p, use_cache=args.kv_cache)
        print(tok.decode(out[0].tolist()))
        if i < args.num_samples - 1:
            print("\n" + "-" * 40 + "\n")


if __name__ == "__main__":
    main()
