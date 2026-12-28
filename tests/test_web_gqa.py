"""Grouped-query attention in the browser engine (web/engine.js) and the exported page."""

import json
import os
import re
import subprocess
import sys

import pytest
import torch

from export_web import fill_template, page_text, weights_blob
from model import GPT, GPTConfig
from test_engine import BPE_TEXT, DIGITS, fp16_model, run_engine, torch_logits
from test_export import TEMPLATE
from test_kv_cache import random_ids
from test_web_rope import node, page_model, session_reference
from tokenizer import BPETokenizer, CharTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def grouped(n_kv_head, pos_emb="rope", block_size=12, vocab_size=10):
    """A 4-query-head model (head size 8) with n_kv_head key/value heads."""
    return GPTConfig(vocab_size=vocab_size, block_size=block_size, n_embd=32, n_head=4, n_layer=2,
                     dropout=0.0, pos_emb=pos_emb, n_kv_head=n_kv_head)


@pytest.mark.parametrize("n_kv_head", [1, 2])
def test_blob_ships_the_grouped_layout(n_kv_head):
    """A grouped export names its key/value heads and ships the smaller (C + 2 x nkv x H, C)
    projection as it is; one key/value head per query head still leaves n_kv_head out."""
    blob = weights_blob(fp16_model(grouped(n_kv_head), seed=0), DIGITS.state(), step=0, val_loss=0.0)
    assert blob["config"]["n_kv_head"] == n_kv_head
    assert blob["tensors"]["blocks.0.sa.qkv.weight"]["shape"] == [32 + 2 * n_kv_head * 8, 32]
    for plain in (None, 4):
        blob = weights_blob(fp16_model(grouped(plain), seed=0), DIGITS.state(), step=0, val_loss=0.0)
        assert "n_kv_head" not in blob["config"]
        assert blob["tensors"]["blocks.0.sa.qkv.weight"]["shape"] == [96, 32]


@node
@pytest.mark.parametrize("pos_emb", ["learned", "rope"])
@pytest.mark.parametrize("n_kv_head", [1, 2, 4])
def test_engine_matches_pytorch_for_grouped_models(n_kv_head, pos_emb, tmp_path):
    """Logits after a whole sequence, from 1 token up to a full window, match PyTorch, and the
    engine builds its cache for the shared heads only."""
    model = fp16_model(grouped(n_kv_head, pos_emb), seed=n_kv_head)
    blob = weights_blob(model, DIGITS.state(), step=0, val_loss=0.0)
    seqs = [[4], [3, 1, 4, 1, 5, 9, 2, 6], random_ids(12, B=1, seed=n_kv_head, vocab=10)[0].tolist()]
    res = run_engine(blob, seqs, tmp_path)
    assert res["kvHeads"] == n_kv_head and res["positions"] == pos_emb
    torch.testing.assert_close(res["logits"], torch_logits(model, seqs), rtol=0, atol=1e-4)


@node
@pytest.mark.parametrize("pos_emb", ["learned", "rope"])
def test_grouped_session_matches_the_pytorch_cache(pos_emb, tmp_path):
    """Step by step through three windows' worth of tokens, a multi-query session gives the
    same probabilities as model.next_logits, through its sliding (rotary) or re-priming
    (learned) window, and the attention view still averages over all 4 query heads."""
    model = fp16_model(grouped(1, pos_emb), seed=7)
    blob = weights_blob(model, DIGITS.state(), step=0, val_loss=0.0)
    seq = random_ids(40, B=1, seed=7, vocab=10)[0].tolist()
    res = run_engine(blob, [[0]], tmp_path, streams=[seq])
    torch.testing.assert_close(res["sessionProbs"][0], session_reference(model, seq), rtol=0, atol=1e-5)
    for n_ids, n_weights, total, _ in res["sessionWindows"][0]:
        assert n_ids == n_weights and abs(total - 1) < 1e-5


@node
def test_engine_runs_a_grouped_bpe_model(tmp_path):
    tok = BPETokenizer.train(BPE_TEXT, vocab_size=300)
    model = fp16_model(grouped(2, block_size=16, vocab_size=tok.vocab_size), seed=8)
    blob = weights_blob(model, tok.state(), step=0, val_loss=0.0)
    ids = tok.encode(BPE_TEXT)[:40]
    res = run_engine(blob, [ids[:16]], tmp_path, streams=[ids])
    torch.testing.assert_close(res["logits"], torch_logits(model, [ids[:16]]), rtol=0, atol=1e-4)
    torch.testing.assert_close(res["sessionProbs"][0], session_reference(model, ids), rtol=0, atol=1e-5)


@node
@pytest.mark.parametrize("bad", [0, 3, 1.5, "2"])
def test_engine_refuses_bad_key_value_head_counts(bad, tmp_path):
    blob = weights_blob(fp16_model(grouped(2), seed=9), DIGITS.state(), step=0, val_loss=0.0)
    blob["config"]["n_kv_head"] = bad
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_engine(blob, [[1]], tmp_path)
    assert "n_kv_head must be a positive divisor of n_head (4)" in err.value.stderr


@node
def test_engine_refuses_weights_that_do_not_match_the_head_count(tmp_path):
    """A grouped projection with n_kv_head missing from the config would be read with the wrong
    row offsets; the engine says so instead of writing nonsense."""
    blob = weights_blob(fp16_model(grouped(1), seed=10), DIGITS.state(), step=0, val_loss=0.0)
    del blob["config"]["n_kv_head"]
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_engine(blob, [[1]], tmp_path)
    assert "blocks.0.sa.qkv.weight has 48 rows, expected 96 for 4 key/value heads" in err.value.stderr


def test_page_names_the_shared_heads_only_when_grouped():
    tok = CharTokenizer(list("abc \n"))
    ckpt = {"step": 1, "val_loss": 1.0}

    def page(n_kv_head, lang):
        cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_embd=16, n_head=4, n_layer=1, dropout=0.0,
                        pos_emb="rope", n_kv_head=n_kv_head)
        return fill_template(TEMPLATE, page_text(GPT(cfg), tok.state(), ckpt, "1 steps", None, lang))

    assert "4 heads, 16-wide, rotary positions, 1 shared key/value head<" in page(1, "shakespeare")
    assert "rotary positions, 2 shared key/value heads<" in page(2, "shakespeare")
    assert "kedudukan berputar (RoPE), 2 kepala kunci/nilai dikongsi<" in page(2, "malay")
    for plain in (None, 4):
        assert "key/value" not in page(plain, "shakespeare") and "kunci/nilai" not in page(plain, "malay")


def test_export_writes_a_grouped_page(tmp_path):
    """export_web.py takes a grouped-query checkpoint (it used to refuse one), and the page's
    float16 weights rebuild a model that matches the checkpoint's."""
    text = "abc ab ca\nbca abc\n" * 20
    tok = CharTokenizer(sorted(set(text)))
    config = GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_embd=16, n_head=4, n_layer=1,
                       dropout=0.0, pos_emb="rope", n_kv_head=1)
    torch.manual_seed(0)
    model = GPT(config).eval()
    path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict(), "model_config": vars(config), "tokenizer": tok.state(),
                "step": 1, "val_loss": 1.0}, path)
    out = tmp_path / "mqa.html"
    subprocess.run([sys.executable, os.path.join(ROOT, "export_web.py"), "--ckpt", str(path), "--out", str(out),
                    "--prompt", "ab", "--training", "1 step"], check=True, cwd=ROOT, capture_output=True)
    page = out.read_text(encoding="utf-8")
    weights = json.loads(re.search(r'id="weights">(.*?)</script>', page).group(1))
    assert weights["config"]["n_kv_head"] == 1
    assert weights["tensors"]["blocks.0.sa.qkv.weight"]["shape"] == [16 + 2 * 4, 16]
    assert "1 shared key/value head" in page
    x = torch.tensor([tok.encode("abc ab")])
    with torch.no_grad():
        torch.testing.assert_close(page_model(weights)(x)[0], model(x)[0], rtol=0, atol=2e-2)
