"""Rotary position embeddings in the browser engine (web/engine.js) and the exported page."""

import base64
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from export_web import fill_template, page_text, weights_blob
from model import GPT, GPTConfig, KVCache
from test_engine import BPE_TEXT, DIGITS, fp16_model, run_engine, torch_logits
from test_export import TEMPLATE
from test_kv_cache import random_ids
from tokenizer import BPETokenizer, CharTokenizer
from wording import PAGES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROPE = GPTConfig(vocab_size=10, block_size=12, n_embd=24, n_head=3, n_layer=2, dropout=0.0, pos_emb="rope")

node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def session_reference(model, seq):
    """Next-token probabilities after every token of seq, through PyTorch's sliding cache."""
    cache = KVCache(model.config.n_layer)
    with torch.no_grad():
        return torch.stack([F.softmax(model.next_logits(torch.tensor([seq[:n]]), cache)[0], dim=-1)
                            for n in range(1, len(seq) + 1)])


def test_blob_says_rope_and_ships_no_position_table():
    model = fp16_model(ROPE, seed=0)
    blob = weights_blob(model, DIGITS.state(), step=0, val_loss=0.0)
    assert blob["config"]["pos_emb"] == "rope"
    assert not any("position" in k or "rope" in k for k in blob["tensors"])
    learned = weights_blob(fp16_model(GPTConfig(**{**vars(ROPE), "pos_emb": "learned"}), seed=0),
                           DIGITS.state(), step=0, val_loss=0.0)
    assert "pos_emb" not in learned["config"]  # learned pages stay as they were


@node
def test_engine_matches_pytorch_for_a_rope_model(tmp_path):
    """Logits after a whole sequence, from 1 token up to a full window, match PyTorch."""
    model = fp16_model(ROPE, seed=1)
    blob = weights_blob(model, DIGITS.state(), step=0, val_loss=0.0)
    seqs = [[4], [3, 1, 4, 1, 5, 9, 2, 6], random_ids(12, B=1, seed=1, vocab=10)[0].tolist()]
    res = run_engine(blob, seqs, tmp_path)
    assert res["positions"] == "rope"
    torch.testing.assert_close(res["logits"], torch_logits(model, seqs), rtol=0, atol=1e-4)


@node
def test_session_slides_like_the_pytorch_cache(tmp_path):
    """Step by step through three windows' worth of tokens, the browser session gives the
    same probabilities as model.next_logits, which drops the oldest position when full."""
    model = fp16_model(ROPE, seed=2)
    blob = weights_blob(model, DIGITS.state(), step=0, val_loss=0.0)
    seq = random_ids(40, B=1, seed=2, vocab=10)[0].tolist()
    res = run_engine(blob, [[0]], tmp_path, streams=[seq])
    torch.testing.assert_close(res["sessionProbs"][0], session_reference(model, seq), rtol=0, atol=1e-5)

    # The attention view shows the last block_size tokens once the window is full, never
    # dropping back to half the window, with one weight per token adding up to 1.
    windows = res["sessionWindows"][0]
    for n, (n_ids, n_weights, total, last) in enumerate(windows, start=1):
        assert n_ids == n_weights == min(n, ROPE.block_size)
        assert abs(total - 1) < 1e-5 and last == seq[n - 1]


@node
def test_long_sessions_stay_accurate(tmp_path):
    """Each key is rotated once by its position in the whole text, so positions keep growing.
    After 600 tokens (50 windows) the session still matches PyTorch, which rotates by position
    in the window."""
    model = fp16_model(ROPE, seed=3)
    blob = weights_blob(model, DIGITS.state(), step=0, val_loss=0.0)
    seq = random_ids(600, B=1, seed=3, vocab=10)[0].tolist()
    res = run_engine(blob, [[0]], tmp_path, streams=[seq])
    torch.testing.assert_close(res["sessionProbs"][0][-50:], session_reference(model, seq)[-50:],
                               rtol=0, atol=1e-5)


@node
def test_learned_session_still_restarts_on_half_the_window(tmp_path):
    """The learned path is unchanged: the window drops back to half when it fills."""
    config = GPTConfig(**{**vars(ROPE), "pos_emb": "learned"})
    model = fp16_model(config, seed=4)
    blob = weights_blob(model, DIGITS.state(), step=0, val_loss=0.0)
    seq = random_ids(30, B=1, seed=4, vocab=10)[0].tolist()
    res = run_engine(blob, [[0]], tmp_path, streams=[seq])
    assert res["positions"] == "learned"
    torch.testing.assert_close(res["sessionProbs"][0], session_reference(model, seq), rtol=0, atol=1e-5)
    sizes = [w[0] for w in res["sessionWindows"][0]]
    assert sizes[:13] == list(range(1, 13)) + [6]  # 12 tokens fill the window, the 13th re-primes on 6


@node
def test_engine_runs_a_rope_bpe_model(tmp_path):
    tok = BPETokenizer.train(BPE_TEXT, vocab_size=300)
    config = GPTConfig(vocab_size=tok.vocab_size, block_size=16, n_embd=16, n_head=2, n_layer=2, dropout=0.0,
                       pos_emb="rope")
    model = fp16_model(config, seed=5)
    blob = weights_blob(model, tok.state(), step=0, val_loss=0.0)
    ids = tok.encode(BPE_TEXT)[:40]
    res = run_engine(blob, [ids[:16]], tmp_path, streams=[ids])
    torch.testing.assert_close(res["logits"], torch_logits(model, [ids[:16]]), rtol=0, atol=1e-4)
    torch.testing.assert_close(res["sessionProbs"][0], session_reference(model, ids), rtol=0, atol=1e-5)


@node
def test_engine_refuses_unknown_positions(tmp_path):
    model = fp16_model(ROPE, seed=6)
    blob = weights_blob(model, DIGITS.state(), step=0, val_loss=0.0)
    blob["config"]["pos_emb"] = "alibi"
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_engine(blob, [[1]], tmp_path)
    assert "unknown position embeddings: alibi" in err.value.stderr


def test_page_names_rotary_positions():
    tok = CharTokenizer(list("abc \n"))
    config = GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.0)
    ckpt = {"step": 1, "val_loss": 1.0}
    for page, phrase in [("shakespeare", "1 layers, 2 heads, 16-wide, rotary positions"),
                         ("malay", "lebar 16, kedudukan berputar (RoPE)")]:
        rope = fill_template(TEMPLATE, page_text(GPT(GPTConfig(**{**vars(config), "pos_emb": "rope"})),
                                                 tok.state(), ckpt, "1 steps", None, page))
        learned = fill_template(TEMPLATE, page_text(GPT(config), tok.state(), ckpt, "1 steps", None, page))
        assert phrase in rope and phrase not in learned
        assert "rotary" not in learned and "berputar" not in learned


def test_export_writes_a_rope_page(tmp_path):
    """export_web.py takes a RoPE checkpoint (it used to refuse one) and tells the engine to rotate."""
    text = "abc ab ca\nbca abc\n" * 20
    tok = CharTokenizer(sorted(set(text)))
    config = GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=1,
                       dropout=0.0, pos_emb="rope")
    torch.manual_seed(0)
    path = tmp_path / "ckpt.pt"
    torch.save({"model": GPT(config).state_dict(), "model_config": vars(config), "tokenizer": tok.state(),
                "step": 1, "val_loss": 1.0}, path)
    out = tmp_path / "rope.html"
    subprocess.run([sys.executable, os.path.join(ROOT, "export_web.py"), "--ckpt", str(path), "--out", str(out),
                    "--prompt", "ab", "--training", "1 step"], check=True, cwd=ROOT, capture_output=True)
    page = out.read_text(encoding="utf-8")
    weights = json.loads(re.search(r'id="weights">(.*?)</script>', page).group(1))
    assert weights["config"]["pos_emb"] == "rope"
    assert "position_embedding_table.weight" not in weights["tensors"]
    assert "rotary positions" in page


def page_model(blob):
    """A PyTorch model holding exactly the float16 weights a page ships."""
    model = GPT(GPTConfig(**blob["config"])).eval()
    sd = {k: torch.from_numpy(np.frombuffer(base64.b64decode(t["b64"]), dtype=np.float16)
                              .astype(np.float32).reshape(t["shape"]).copy())
          for k, t in blob["tensors"].items()}
    model.load_state_dict(sd, strict=False)
    missing = set(model.state_dict()) - set(sd)
    assert not any("tril" not in k for k in missing), missing  # only the rebuilt causal masks
    return model


MAIN_PAGE = os.path.join(ROOT, "docs", "index.html")
ROPE_PAGE = os.path.join(ROOT, "docs", "rope.html")
MAIN_CKPT = os.path.join(ROOT, "checkpoints", "rope.pt")


def test_main_page_is_the_rotary_model():
    """docs/index.html runs the committed rotary checkpoint: a 65-character model with
    pos_emb "rope", a 64-character window and no position table, with whole speeches in its
    sample. (test_engine.py checks that it rebuilds from checkpoints/rope.pt byte for byte.)"""
    page = open(MAIN_PAGE, encoding="utf-8").read()
    for name in ("engine.js", "tokenizer.js"):
        assert open(os.path.join(ROOT, "web", name), encoding="utf-8").read() in page, name
    script = TEMPLATE.split("const UI = {{ui}};")[1]
    assert "{{" not in script and script in page
    weights = json.loads(re.search(r'id="weights">(.*?)</script>', page).group(1))
    assert weights["config"]["pos_emb"] == "rope" and weights["config"]["block_size"] == 64
    assert weights["tokenizer"]["type"] == "char" and len(weights["tokenizer"]["chars"]) == 65
    assert not any("position" in k for k in weights["tensors"])
    assert "rotary positions" in page and '<html lang="en">' in page
    assert "<dt>Parameters</dt><dd>808,513</dd>" in page
    ckpt = torch.load(MAIN_CKPT, map_location="cpu", weights_only=False)
    assert weights["step"] == ckpt["step"] and weights["val_loss"] == ckpt["val_loss"]
    sample = json.loads(re.search(r'id="sample">(.*?)</script>', page).group(1))
    assert sample["prompt"] == PAGES["shakespeare"].prompt
    assert sample["text"].count("\n\n") >= 1 and not sample["text"].endswith("\n")  # whole speeches


def test_old_rope_page_sends_visitors_to_the_main_page():
    """docs/rope.html was the rotary model's own page; now that the main page runs that model,
    it is a small redirect to index.html instead of a 2 MB copy, so old links keep working."""
    page = open(ROPE_PAGE, encoding="utf-8").read()
    assert len(page) < 2000 and "weights" not in page
    assert '<meta http-equiv="refresh" content="0; url=index.html">' in page
    assert '<link rel="canonical" href="index.html">' in page
    assert '<a href="index.html">' in page


@node
def test_main_page_runs_like_pytorch(tmp_path):
    """The page's own weights give the same logits in the engine as in PyTorch, and its
    writing session matches the sliding cache past the end of the first window."""
    page = open(MAIN_PAGE, encoding="utf-8").read()
    blob = json.loads(re.search(r'id="weights">(.*?)</script>', page).group(1))
    model = page_model(blob)
    tok = CharTokenizer(blob["tokenizer"]["chars"])
    text = ("ROMEO:\nBut, soft! what light through yonder window breaks?\n"
            "It is the east, and Juliet is the sun.\n")
    seq = tok.encode(text)
    assert len(seq) > model.config.block_size  # the session has to slide at least once
    res = run_engine(blob, [seq[:64]], tmp_path, streams=[seq])
    torch.testing.assert_close(res["logits"], torch_logits(model, [seq[:64]]), rtol=0, atol=1e-4)
    torch.testing.assert_close(res["sessionProbs"][0], session_reference(model, seq), rtol=0, atol=1e-5)
