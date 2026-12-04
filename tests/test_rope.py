"""Rotary position embeddings (--pos-emb rope) and the sliding key/value cache they allow."""

import os
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

import evaluate
import export_web
from model import GPT, GPTConfig, KVCache, apply_rope, rope_tables
from test_kv_cache import random_ids, reference_context, tiny_model
from tokenizer import CharTokenizer
from train import settings_mismatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "checkpoints", "ckpt.pt")

ROPE = GPTConfig(vocab_size=11, block_size=16, n_embd=24, n_head=3, n_layer=2, dropout=0.0, pos_emb="rope")
LEARNED = GPTConfig(**{**vars(ROPE), "pos_emb": "learned"})


def test_rotation_keeps_lengths_and_position_zero_is_untouched():
    x = torch.randn(2, 3, 10, 8)
    cos, sin = rope_tables(10, 8)
    y = apply_rope(x, cos, sin)
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))  # a rotation never stretches a vector
    torch.testing.assert_close(y[:, :, 0], x[:, :, 0])           # angle 0 at position 0
    assert not torch.allclose(y[:, :, 1:], x[:, :, 1:])


def test_rotation_turns_each_pair_by_its_own_frequency():
    """Pair i of position p is turned by p * 10000^(-2i/H), worked out here with complex numbers."""
    H, T = 8, 6
    x = torch.randn(1, 1, T, H)
    cos, sin = rope_tables(T, H)
    y = apply_rope(x, cos, sin)
    z = torch.complex(x[..., 0::2], x[..., 1::2])                            # (1, 1, T, H/2)
    freq = 10000.0 ** (-torch.arange(0, H, 2, dtype=torch.float32) / H)       # (H/2,)
    angle = torch.arange(T, dtype=torch.float32)[:, None] * freq              # (T, H/2)
    want = z * torch.polar(torch.ones_like(angle), angle)
    torch.testing.assert_close(y[..., 0::2], want.real)
    torch.testing.assert_close(y[..., 1::2], want.imag)


def test_scores_depend_only_on_the_offset():
    """q at m against k at n scores the same as q at m+s against k at n+s."""
    H, T = 16, 40
    cos, sin = rope_tables(T, H)
    q, k = torch.randn(H), torch.randn(H)

    def score(m, n):
        qm = apply_rope(q.view(1, 1, 1, H), cos[m:m + 1], sin[m:m + 1])
        kn = apply_rope(k.view(1, 1, 1, H), cos[n:n + 1], sin[n:n + 1])
        return (qm * kn).sum()

    for m, n in [(5, 2), (9, 9), (20, 3)]:
        for s in (1, 7, 15):
            torch.testing.assert_close(score(m + s, n + s), score(m, n), rtol=0, atol=1e-5)
    assert not torch.allclose(score(5, 2), score(5, 3))  # but a different offset does change it


def test_rope_model_has_no_position_table():
    small = dict(vocab_size=65, block_size=64, n_embd=128, n_head=4, n_layer=4, dropout=0.0)
    learned, rope = GPT(GPTConfig(**small)), GPT(GPTConfig(**small, pos_emb="rope"))
    assert learned.num_params() == 816_705  # the committed checkpoint's size
    assert learned.num_params() - rope.num_params() == 64 * 128
    assert not hasattr(rope, "position_embedding_table")
    assert not any("position" in k or "rope" in k for k in rope.state_dict())  # the tables aren't saved
    with pytest.raises(AssertionError, match="pos_emb"):
        GPT(GPTConfig(**small, pos_emb="sinusoidal"))


def test_learned_is_still_the_default_and_builds_the_same_model():
    """An unchanged config draws exactly the same starting weights as before the option existed."""
    assert GPTConfig().pos_emb == "learned"
    ckpt = torch.load(CKPT, map_location="cpu")
    assert "pos_emb" not in ckpt["model_config"]  # saved before the option existed
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])  # strict: the position table is still there
    torch.manual_seed(0)
    a = GPT(LEARNED).state_dict()
    torch.manual_seed(0)
    b = GPT(GPTConfig(**{k: v for k, v in vars(LEARNED).items() if k != "pos_emb"})).state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_rope_model_is_causal():
    model = tiny_model(seed=1, config=ROPE)
    seq = random_ids(12, seed=1)
    changed = seq.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % ROPE.vocab_size
    with torch.no_grad():
        torch.testing.assert_close(model(seq)[0][:, :8], model(changed)[0][:, :8])
        assert not torch.allclose(model(seq)[0][:, 8:], model(changed)[0][:, 8:])


def test_rope_model_sees_positions():
    """Without a position table the model still tells orders apart: 'ab' and 'ba' differ at layer 0."""
    model = tiny_model(seed=2, config=ROPE)
    with torch.no_grad():
        ab = model(torch.tensor([[3, 5, 7]]))[0][0, -1]
        ba = model(torch.tensor([[5, 3, 7]]))[0][0, -1]
    assert not torch.allclose(ab, ba)


def test_rope_cache_in_pieces_matches_one_forward_pass():
    model = tiny_model(seed=3, config=ROPE)
    seq = random_ids(ROPE.block_size, seed=3)
    with torch.no_grad():
        want = model(seq)[0]
        cache = KVCache(ROPE.n_layer)
        got = torch.cat([model(seq[:, a:b], cache=cache)[0] for a, b in [(0, 5), (5, 6), (6, 16)]], dim=1)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


def sliding_reference(model: GPT, seq: torch.Tensor) -> torch.Tensor:
    """Logits for every prefix of seq under sliding-window attention, without any cache.

    The same weights in a model whose block_size covers all of seq (rotary models have no
    position table, so nothing changes size), with the causal mask cut to a band: token i
    attends to tokens i-block+1..i only. That is what a cache that drops its oldest position
    computes, written as one ordinary forward pass with absolute positions 0..N-1.
    """
    block, N = model.config.block_size, seq.size(1)
    long = GPT(GPTConfig(**{**vars(model.config), "block_size": N})).eval()
    long.load_state_dict(model.state_dict())
    band = torch.tril(torch.ones(N, N)) - torch.tril(torch.ones(N, N), diagonal=-block)
    for blk in long.blocks:
        blk.sa.tril.copy_(band)
    with torch.no_grad():
        return long(seq)[0]  # (B, N, vocab)


def test_sliding_cache_is_sliding_window_attention():
    """Step by step, next_logits with a full rotary cache equals banded attention over the whole text."""
    model = tiny_model(seed=4, config=ROPE)
    seq = random_ids(50, seed=4)
    want = sliding_reference(model, seq)
    cache = KVCache(ROPE.n_layer)
    with torch.no_grad():
        for t in range(1, 51):
            got = model.next_logits(seq[:, :t], cache)
            torch.testing.assert_close(got, want[:, t - 1], rtol=0, atol=1e-4)
            assert len(cache) == min(t, ROPE.block_size) and cache.seen == t  # it slides, never restarts


def test_sliding_cache_keeps_more_than_the_window():
    """Past the window, the sliding cache is not a fresh pass over the last block_size tokens:
    layer 2's cached keys still carry tokens that have left the window. With one layer it is."""
    seq = random_ids(30, seed=5)
    for n_layer, same in [(1, True), (2, False)]:
        config = GPTConfig(**{**vars(ROPE), "n_layer": n_layer})
        model = tiny_model(seed=5, config=config)
        cache = KVCache(n_layer)
        with torch.no_grad():
            for t in range(1, 30):
                got = model.next_logits(seq[:, :t], cache)
            fresh = model(seq[:, 29 - ROPE.block_size:29])[0][:, -1]
        assert torch.allclose(got, fresh, atol=1e-5) == same


def test_rope_cached_generate_matches_uncached_inside_the_window():
    model = tiny_model(seed=6, config=ROPE)
    prompt = random_ids(3, seed=6)
    torch.manual_seed(1)
    plain = model.generate(prompt, ROPE.block_size - 3, temperature=0.9)
    torch.manual_seed(1)
    cached = model.generate(prompt, ROPE.block_size - 3, temperature=0.9, use_cache=True)
    assert torch.equal(cached, plain)
    torch.manual_seed(1)
    long = model.generate(prompt, 3 * ROPE.block_size, use_cache=True)  # runs on past the window
    assert long.shape == (2, 3 + 3 * ROPE.block_size)


def test_learned_cache_still_restarts_on_half_the_window():
    model = tiny_model(seed=7, config=LEARNED)
    seq = random_ids(20, seed=7)
    cache = KVCache(LEARNED.n_layer)
    with torch.no_grad():
        lengths = [(model.next_logits(seq[:, :t], cache), len(cache))[1] for t in range(1, 21)]
    assert lengths == list(range(1, 17)) + [8, 9, 10, 11]


def test_cached_nll_scores_what_cached_generation_sees():
    ids = random_ids(45, B=1, seed=8)[0]
    # rotary: the sliding window, checked against banded attention
    model = tiny_model(seed=8, config=ROPE)
    nll, n = evaluate.cached_nll(model, ids)
    logp = F.log_softmax(sliding_reference(model, ids[None])[0, :-1], dim=-1)
    assert n == 44
    assert abs(nll - (-logp.gather(1, ids[1:, None]).sum().item())) < 1e-3
    # learned: the half-window rule, checked against a forward pass over each context it picks
    model = tiny_model(seed=8, config=LEARNED)
    nll, n = evaluate.cached_nll(model, ids)
    want = 0.0
    with torch.no_grad():
        for t, (start, end) in enumerate(reference_context(44, LEARNED.block_size), start=1):
            want -= F.log_softmax(model(ids[None, start:end])[0][0, -1], dim=-1)[ids[t]].item()
    assert n == 44 and abs(nll - want) < 1e-3


def test_cached_nll_inside_one_window_equals_total_nll():
    """While the text fits in the window, scoring through the cache is the ordinary score."""
    for config in (ROPE, LEARNED):
        model = tiny_model(seed=9, config=config)
        model.train()
        ids = random_ids(ROPE.block_size + 1, B=1, seed=9)[0]
        cached, n = evaluate.cached_nll(model, ids)
        plain, m = evaluate.total_nll(model, ids)
        assert n == m == ROPE.block_size and abs(cached - plain) < 1e-3
        assert model.training  # left as it was found


def test_evaluate_kv_cache_flag_refuses_other_context_options(tmp_path):
    for extra in (["--stride", "8"], ["--window", "8"], ["--by-context"]):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py"), "--kv-cache", *extra, CKPT],
                           capture_output=True, text=True, cwd=ROOT, timeout=120)
        assert r.returncode != 0 and "--kv-cache" in r.stderr


def test_resume_files_from_before_pos_emb_count_as_learned():
    saved = {"seed": 1, "tie_weights": False}
    assert settings_mismatch(saved, {**saved, "pos_emb": "learned"}) == []
    assert settings_mismatch(saved, {**saved, "pos_emb": "rope"}) == ["  pos_emb: 'learned' in resume.pt, 'rope' now"]


def test_export_refuses_a_rope_checkpoint(tmp_path, monkeypatch, capsys):
    tok = CharTokenizer(list("abc \n"))
    config = GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=1,
                       dropout=0.0, pos_emb="rope")
    path = tmp_path / "ckpt.pt"
    torch.save({"model": GPT(config).state_dict(), "model_config": vars(config), "tokenizer": tok.state(),
                "step": 1, "val_loss": 1.0}, path)
    monkeypatch.setattr(sys, "argv", ["export_web.py", "--ckpt", str(path), "--out", str(tmp_path / "x.html")])
    with pytest.raises(SystemExit):
        export_web.main()
    assert "web/engine.js only has learned" in capsys.readouterr().err
    assert not (tmp_path / "x.html").exists()


def test_train_and_sample_with_rope(tmp_path):
    data = tmp_path / "tiny.txt"
    data.write_text("To be, or not to be, that is the question.\n" * 40, encoding="utf-8")
    out = tmp_path / "run"
    cmd = [
        sys.executable, os.path.join(ROOT, "train.py"), "--config", "small", "--data", str(data),
        "--out", str(out), "--device", "cpu", "--max-iters", "4", "--eval-interval", "2",
        "--eval-iters", "2", "--batch-size", "4", "--block-size", "8", "--n-embd", "16",
        "--n-head", "2", "--n-layer", "1", "--pos-emb", "rope",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "rotary position embeddings" in result.stdout

    ckpt = torch.load(out / "ckpt.pt", map_location="cpu", weights_only=False)
    assert ckpt["model_config"]["pos_emb"] == "rope"
    assert "position_embedding_table.weight" not in ckpt["model"]
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])  # strict

    sample = subprocess.run([sys.executable, os.path.join(ROOT, "sample.py"), "--ckpt", str(out / "final.pt"),
                             "--tokens", "30", "--kv-cache", "--prompt", "To"],
                            capture_output=True, text=True, cwd=tmp_path, timeout=120)
    assert sample.returncode == 0, sample.stderr
