"""
Build the browser demo (docs/index.html) from a trained checkpoint.

The page embeds the weights as float16 and the tokenizer state, and runs
the model in JavaScript (web/engine.js, with web/tokenizer.js), so it works
as a static site: open it locally or host the docs/ folder on GitHub Pages.
Character-level and BPE checkpoints both work, with learned or rotary positions
(train.py --pos-emb rope) and with grouped-query attention (train.py --n-kv-head),
and the page's wording and spec table are filled in for whichever tokenizer it is
(characters or tokens). --page picks the language and wording (wording.py):
English for Shakespeare, or Bahasa Melayu for a model trained on prepare_malay.py's text.

Usage:
    python export_web.py                     # docs/index.html from checkpoints/rope.pt
    python export_web.py --ckpt checkpoints/ckpt.pt --out docs/learned.html
    python export_web.py --ckpt checkpoints/bpe/ckpt.pt --out docs/bpe.html
    python export_web.py --ckpt checkpoints/mqa/final.pt --out mqa.html   # a grouped-query model
    python export_web.py --page malay --ckpt checkpoints/malay_bpe/ckpt.pt --out docs/malay.html
"""

import argparse
import base64
import json
import os
from dataclasses import asdict

import numpy as np
import torch

from data import DEFAULT_PATH, load_dataset, split_text
from evaluate import evaluate_text
from model import GPT, GPTConfig
from tokenizer import load_tokenizer
from wording import PAGES, PageFacts, fields

HERE = os.path.dirname(os.path.abspath(__file__))
# The main demo runs the committed rotary-position model; the learned-position model it
# replaced is still committed, as the baseline the results compare against.
DEFAULT_CKPT = os.path.join(HERE, "checkpoints", "rope.pt")
LEARNED_CKPT = os.path.join(HERE, "checkpoints", "ckpt.pt")
# The learned checkpoint was saved before train.py recorded how long it trained and on what.
LEARNED_TRAINING = "5,000 steps, 10 min, 2-core CPU"


def weights_blob(model: GPT, tokenizer: dict, step: int, val_loss: float) -> dict:
    """Pack a model's weights as float16 base64 tensors for web/engine.js.

    tokenizer is the state tokenizer.py saves ({"type": "char", "chars": [...]} or
    {"type": "bpe", "merges": [...]}); web/tokenizer.js rebuilds the same tokenizer from it.
    """
    tensors = {}
    for k, v in model.state_dict().items():
        if k.endswith("tril"):  # the causal mask is rebuilt in JS, no need to ship it
            continue
        if k == "lm_head.weight" and model.config.tie_weights:
            continue  # the same matrix as token_embedding_table.weight; engine.js reuses that one
        a = v.detach().float().cpu().numpy().astype(np.float16)
        tensors[k] = {"shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode()}
    config = asdict(model.config)
    # A grouped-query model ships its number of key/value heads, and its sa.qkv.weight has
    # C + 2 * n_kv_head * H rows; engine.js reads both. With one key/value head per query head
    # (n_kv_head None or n_head) it is left out, which keeps every page exactly as it was
    # before grouped-query attention existed.
    if model.config.kv_heads == model.config.n_head:
        del config["n_kv_head"]
    if config["pos_emb"] == "learned":
        # web/engine.js treats a missing pos_emb as learned, so leaving it out keeps
        # learned-position pages exactly as they were before pos_emb existed.
        del config["pos_emb"]
    # A rotary model has no position table to ship: engine.js rotates queries and keys
    # itself from config["pos_emb"] == "rope" (its tables aren't in the state dict either).
    return {
        "config": config,
        "tokenizer": tokenizer,
        "step": step,
        "val_loss": val_loss,
        "tensors": tensors,
    }


def training_summary(ckpt: dict) -> str:
    """'5,000 steps, 11 min, 2-core CPU' from what train.py saves in a checkpoint.

    minutes is the time when the checkpoint was saved, so it only describes the whole run
    when the best step was the last one; otherwise it is left out.
    """
    last = ckpt["history"][-1]["step"] if ckpt.get("history") else ckpt["step"]
    steps = ckpt.get("max_iters", last)
    parts = [f"{steps:,} steps"]
    if "minutes" in ckpt and ckpt["step"] == steps:
        parts.append(f"{ckpt['minutes']:.0f} min")
    if "hardware" in ckpt:
        parts.append(ckpt["hardware"])
    return ", ".join(parts)


def page_text(model: GPT, tok_state: dict, ckpt: dict, training: str, val_stats: dict | None,
              page: str = "shakespeare", prompt: str | None = None) -> dict:
    """The page's wording and spec table for this checkpoint, keyed by template placeholder.

    The numbers come from the model and checkpoint; the words come from wording.py's page
    (English for Shakespeare, Bahasa Melayu for Malay Wikipedia). A BPE model talks about
    tokens instead of characters, and gets its context in characters and its bits per
    character from val_stats (evaluate_text on the validation split) when the text is there.
    """
    cfg = model.config
    bpe = tok_state["type"] == "bpe"
    facts = PageFacts(
        bpe=bpe,
        block_size=cfg.block_size,
        vocab_size=cfg.vocab_size,
        n_merges=len(tok_state["merges"]) if bpe else 0,
        n_params=model.num_params(),
        n_layer=cfg.n_layer, n_head=cfg.n_head, n_embd=cfg.n_embd,
        val_loss=ckpt["val_loss"],
        step=ckpt["step"],
        training=training,
        prompt=PAGES[page].prompt if prompt is None else prompt,
        chars_per_token=val_stats["chars_per_token"] if val_stats else None,
        bits_per_char=val_stats["bits_per_char"] if val_stats else None,
        rope=cfg.pos_emb == "rope",
        n_kv_head=cfg.kv_heads if cfg.kv_heads != cfg.n_head else None,  # only named when grouped
    )
    return fields(page, facts)


def fill_template(page: str, fields: dict) -> str:
    """Put the page_text() wording into web/template.html's {{placeholders}}."""
    for key, value in fields.items():
        page = page.replace("{{" + key + "}}", value)
    if "{{" in page:
        raise ValueError(f"unfilled placeholder in web/template.html near {page[page.index('{{'):][:40]!r}")
    return page


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--out", default=os.path.join(HERE, "docs", "index.html"))
    p.add_argument("--page", choices=PAGES.keys(), default="shakespeare",
                   help="the page's language and wording: shakespeare (English) or malay (Bahasa Melayu)")
    p.add_argument("--prompt", default=None,
                   help="prompt for the sample shown on load (default: the page's, e.g. ROMEO:)")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--data", default=None,
                   help="training text, for a BPE model's bits per character (default: the page's)")
    p.add_argument("--training", default=None,
                   help='the spec table\'s training row, e.g. "5,000 steps, 10 min, 2-core CPU" '
                        "(default: built from what train.py saved in the checkpoint)")
    args = p.parse_args()
    page_spec = PAGES[args.page]
    prompt = page_spec.prompt if args.prompt is None else args.prompt
    data_path = args.data or (os.path.join(HERE, page_spec.data) if page_spec.data else DEFAULT_PATH)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    tok = load_tokenizer(ckpt)  # also handles checkpoints that only stored the character list

    # Seed before building the model: construction draws random init weights, so the
    # seed has to come first for the sample below to be the same on every rebuild.
    torch.manual_seed(args.seed)
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])  # converts old per-head checkpoints
    model.eval()

    # Export what the loaded model holds, so the page always gets the current layout
    # (fused sa.qkv.weight) even when the checkpoint was saved in the old one.
    try:
        weights = weights_blob(model, tok.state(), ckpt["step"], ckpt["val_loss"])
    except ValueError as e:
        p.error(f"{args.ckpt}: {e}")

    # Sample shown before the visitor presses Write, ending on a complete speech (or, for
    # prose, a complete sentence). Both tokenizers decode back to exactly the prompt, so
    # slicing it off by length works.
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    text = tok.decode(model.generate(idx, 420, temperature=0.8)[0].tolist())[len(prompt):]
    sample = {"prompt": prompt, "text": page_spec.trim_sample(text)}

    # A BPE page states its context in characters and its bits per character, measured on
    # the validation split. Skipped (with a note) if the text can't be read or downloaded.
    val_stats = None
    if tok.state()["type"] == "bpe":
        try:
            val_stats = evaluate_text(model, tok, split_text(load_dataset(data_path))[1])
            print(f"validation split: {val_stats['chars_per_token']:.2f} chars/token, "
                  f"{val_stats['bits_per_char']:.3f} bits/char")
        except OSError as e:
            print(f"skipping bits per character, could not read the dataset: {e}")
    training = args.training
    if training is None:
        old = "minutes" not in ckpt and os.path.abspath(args.ckpt) == LEARNED_CKPT
        training = LEARNED_TRAINING if old else training_summary(ckpt)
    text_fields = page_text(model, tok.state(), ckpt, training, val_stats, args.page, prompt)

    def embed(obj):
        return json.dumps(obj).replace("</", "<\\/")

    with open(os.path.join(HERE, "web", "template.html"), encoding="utf-8") as f:
        page = f.read()
    with open(os.path.join(HERE, "web", "tokenizer.js"), encoding="utf-8") as f:
        tokenizer_js = f.read()
    with open(os.path.join(HERE, "web", "engine.js"), encoding="utf-8") as f:
        engine = f.read()
    # Wording first, while the page is only the template; then the scripts; the weights and
    # sample are data and must not be searched for placeholders.
    page = fill_template(page, text_fields)
    page = page.replace("__TOKENIZER__", tokenizer_js).replace("__ENGINE__", engine)
    page = page.replace("__WEIGHTS__", embed(weights)).replace("__SAMPLE__", embed(sample))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {args.out} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
