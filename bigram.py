"""
Baseline: a bigram language model.

Each character predicts the next one using only itself, no context at all.
This is the starting point the GPT is compared against.

A bigram model is just a 65 x 65 table, so besides training one with gradient descent
(the way the lecture does), the best possible table can be written down directly by
counting: row i holds how often each character followed character i in the training
text. Both are scored on the whole validation split in bits per character, the same
number evaluate.py gives for the GPT checkpoints, so the baseline sits on the same scale.

Usage:
    python bigram.py                 # train for 3,000 steps, sample, then score on the full split
    python bigram.py --counts-only   # skip training: score the counted table only (about a second)
    python bigram.py --alpha 0.1     # add-alpha smoothing for the counted table (default 1)
"""

import argparse
import math
import os

import torch
import torch.nn as nn
from torch.nn import functional as F

from data import DEFAULT_PATH, get_batch, load_dataset, pick_device, split_text
from tokenizer import CharTokenizer

batch_size = 32
block_size = 8
max_iters = 3000
eval_interval = 300
eval_iters = 200
learning_rate = 1e-2


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        # Row i of this table holds the logits for "what comes after token i".
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)  # (B, T, vocab_size)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx


@torch.no_grad()
def estimate_loss(model, train_data, val_data, device):
    """Mean loss over eval_iters random batches of each split, as printed during training."""
    model.eval()
    out = {}
    for name, split in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, block_size, batch_size, device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def count_table(ids: torch.Tensor, vocab_size: int, alpha: float = 1.0) -> torch.Tensor:
    """Log-probabilities of the next token given the current one, counted from ids.

    Returns a (vocab_size, vocab_size) tensor whose row i is log P(next | current = i):
    the number of times each token followed i, plus alpha, normalised. With alpha = 0 this
    is the maximum-likelihood bigram, the table no amount of training can beat on ids
    itself; alpha > 0 (add-alpha smoothing) keeps pairs never seen in training from
    getting probability 0, which would make the validation loss infinite.
    """
    if ids.ndim != 1 or len(ids) < 2:
        raise ValueError("ids must be a 1D tensor of at least 2 tokens")
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    if alpha < 0:
        raise ValueError(f"alpha must be non-negative, got {alpha}")
    counts = torch.zeros(vocab_size, vocab_size, dtype=torch.float64)
    # Each (current, next) pair adds one to its cell: flatten the pair to one index into V*V cells.
    pairs = ids[:-1] * vocab_size + ids[1:]                                       # (N-1,)
    counts.view(-1).index_add_(0, pairs, torch.ones(len(pairs), dtype=torch.float64))
    counts += alpha
    # A row with no counts and no smoothing has nothing to normalise; leave it at -inf.
    return (counts / counts.sum(dim=1, keepdim=True)).log()                       # (V, V)


@torch.no_grad()
def table_from_model(model: BigramLanguageModel) -> torch.Tensor:
    """The trained model's (V, V) log-probability table: a log-softmax over each row of logits."""
    return F.log_softmax(model.token_embedding_table.weight.double(), dim=-1).cpu()


def score(log_probs: torch.Tensor, ids: torch.Tensor) -> dict:
    """Score every token of ids after the first, exactly once, with a bigram log-prob table.

    A bigram only ever looks at the previous token, so unlike evaluate.py there are no
    windows to slide: target t is scored with row ids[t-1]. The first token has nothing
    before it and isn't predicted, the same rule evaluate.py uses, so bits per character
    here is directly comparable with the GPT checkpoints' numbers. With the character
    tokenizer a token is one character, so bits per token and bits per character match.
    """
    if ids.ndim != 1 or len(ids) < 2:
        raise ValueError("ids must be a 1D tensor of at least 2 tokens")
    if log_probs.ndim != 2 or log_probs.shape[0] != log_probs.shape[1]:
        raise ValueError(f"log_probs must be square, got {log_probs.shape}")
    nll = -log_probs[ids[:-1], ids[1:]].sum().item()                              # nats, over N-1 targets
    n = len(ids) - 1
    return {"tokens": n, "loss": nll / n, "bits_per_char": nll / n / math.log(2)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Bigram baseline, trained and counted, scored on the full split.")
    p.add_argument("--data", default=DEFAULT_PATH, help="training text (default: Tiny Shakespeare)")
    p.add_argument("--alpha", type=float, default=1.0,
                   help="add-alpha smoothing for the counted table (0 = plain counts)")
    p.add_argument("--counts-only", action="store_true",
                   help="skip training and sampling; only score the counted table")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    if args.alpha < 0:
        p.error(f"--alpha must be non-negative, got {args.alpha}")
    if not isinstance(args.data, str) or not args.data.strip():
        p.error(f"--data path must be a non-empty string, got {args.data!r}")
    if not os.path.exists(args.data):
        p.error(f"dataset file does not exist: {args.data}")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(1337)
    device = pick_device(args.device)

    text = load_dataset(args.data)
    tok = CharTokenizer.from_text(text)
    # The same character split train.py and evaluate.py use: the first 90% for training.
    train_text, val_text = split_text(text)
    train_data = torch.tensor(tok.encode(train_text), dtype=torch.long)
    val_data = torch.tensor(tok.encode(val_text), dtype=torch.long)

    rows = []
    if not args.counts_only:
        model = BigramLanguageModel(tok.vocab_size).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

        for it in range(max_iters + 1):
            if it % eval_interval == 0:
                losses = estimate_loss(model, train_data, val_data, device)
                print(f"step {it:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}")
            xb, yb = get_batch(train_data, block_size, batch_size, device)
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        context = torch.zeros((1, 1), dtype=torch.long, device=device)
        print("\n--- sample ---")
        print(tok.decode(model.generate(context, max_new_tokens=500)[0].tolist()))
        rows.append((f"trained, {max_iters:,} steps", table_from_model(model)))

    rows.append((f"counted, alpha {args.alpha:g}", count_table(train_data, tok.vocab_size, args.alpha)))

    print(f"\nfull validation split: {len(val_text):,} characters\n")
    print("| Bigram | Train loss | Val loss | Bits/char (val) |")
    print("|---|---|---|---|")
    for name, table in rows:
        tr, va = score(table, train_data), score(table, val_data)
        print(f"| {name} | {tr['loss']:.4f} | {va['loss']:.4f} | **{va['bits_per_char']:.3f}** |")
    print(f"| uniform over {tok.vocab_size} characters | | {math.log(tok.vocab_size):.4f} | "
          f"{math.log2(tok.vocab_size):.3f} |")


if __name__ == "__main__":
    main()
