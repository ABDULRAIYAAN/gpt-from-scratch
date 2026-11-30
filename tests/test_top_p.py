"""Nucleus (top-p) sampling: which tokens it keeps, and that generate() only ever samples those."""

import math
import os
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from model import GPT, top_p_filter
from test_kv_cache import TINY, random_ids, tiny_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def logits_for(probs):
    """Logits (1, V) whose softmax is exactly the given probabilities."""
    return torch.tensor([[math.log(p) for p in probs]])


def kept(logits, top_p):
    """Indices of the tokens top_p_filter leaves in each row."""
    out = top_p_filter(logits, top_p)
    return [torch.nonzero(row > float("-inf")).flatten().tolist() for row in out]


def test_keeps_the_fewest_tokens_that_reach_top_p():
    probs = [0.05, 0.5, 0.15, 0.3]  # ranked: 1 (0.5), 3 (0.3), 2 (0.15), 0 (0.05)
    lg = logits_for(probs)
    assert kept(lg, 0.4) == [[1]]           # the top token alone covers 0.4
    assert kept(lg, 0.49) == [[1]]
    assert kept(lg, 0.51) == [[1, 3]]       # 0.5 is just short, 0.5 + 0.3 is enough
    assert kept(lg, 0.79) == [[1, 3]]
    assert kept(lg, 0.81) == [[1, 2, 3]]
    assert kept(lg, 0.96) == [[0, 1, 2, 3]]
    assert kept(lg, 1.0) == [[0, 1, 2, 3]]


def test_always_keeps_the_most_likely_token():
    lg = torch.randn(4, 30, generator=torch.Generator().manual_seed(0))
    out = top_p_filter(lg, 1e-6)
    assert torch.equal(torch.isfinite(out).sum(dim=-1), torch.ones(4, dtype=torch.long))
    assert torch.equal(out.argmax(dim=-1), lg.argmax(dim=-1))


def test_kept_logits_are_unchanged_and_rows_are_independent():
    g = torch.Generator().manual_seed(1)
    lg = torch.randn(3, 20, generator=g) * 3
    lg[1] = lg[1] * 0.1  # a nearly flat row should keep far more tokens than a peaked one
    out = top_p_filter(lg, 0.9)
    keep = torch.isfinite(out)
    assert torch.equal(out[keep], lg[keep])
    for b in range(3):  # each row filtered on its own gives the same result
        assert torch.equal(top_p_filter(lg[b:b + 1], 0.9), out[b:b + 1])
    assert keep[1].sum() > keep[0].sum() and keep[1].sum() > keep[2].sum()
    # what's left is the smallest set reaching 0.9: dropping its least likely token falls short
    probs = F.softmax(lg, dim=-1)
    for b in range(3):
        mass = probs[b][keep[b]]
        assert mass.sum() >= 0.9 - 1e-6
        assert mass.sum() - mass.min() < 0.9


def test_does_not_depend_on_token_order():
    g = torch.Generator().manual_seed(2)
    lg = torch.randn(2, 40, generator=g) * 2
    perm = torch.randperm(40, generator=g)
    assert torch.equal(top_p_filter(lg, 0.7)[:, perm], top_p_filter(lg[:, perm], 0.7))


def test_does_not_modify_its_input():
    lg = torch.randn(2, 10)
    before = lg.clone()
    top_p_filter(lg, 0.5)
    assert torch.equal(lg, before)


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_refuses_a_top_p_outside_0_1(bad):
    with pytest.raises(ValueError, match="top_p"):
        top_p_filter(torch.randn(1, 5), bad)
    with pytest.raises(ValueError, match="top_p"):
        tiny_model().generate(random_ids(2), 3, top_p=bad)


def test_samples_follow_the_renormalised_nucleus():
    """Sampling 20,000 times only ever gives kept tokens, at their renormalised rates."""
    probs = [0.4, 0.25, 0.2, 0.1, 0.05]  # top_p 0.8 keeps the first three
    lg = logits_for(probs).repeat(20_000, 1)
    torch.manual_seed(0)
    draws = GPT._sample(lg, 1.0, None, 0.8).flatten()
    counts = torch.bincount(draws, minlength=5).float() / len(draws)
    assert counts[3] == 0 and counts[4] == 0
    want = torch.tensor([0.4, 0.25, 0.2]) / 0.85
    torch.testing.assert_close(counts[:3], want, rtol=0, atol=0.015)


def test_top_p_works_with_temperature_and_top_k():
    """Temperature first, then top-k, then top-p on what top-k left."""
    lg = logits_for([0.4, 0.3, 0.2, 0.1])
    # top-k 2 leaves 0.4 and 0.3, renormalised to 0.571 and 0.429: top_p 0.5 keeps one, 0.6 keeps both
    assert torch.isfinite(_filtered(lg, 1.0, 2, 0.5)).sum() == 1
    assert torch.isfinite(_filtered(lg, 1.0, 2, 0.6)).sum() == 2
    # a high temperature flattens the distribution, so the same top_p keeps more tokens
    assert torch.isfinite(_filtered(lg, 3.0, None, 0.7)).sum() > torch.isfinite(_filtered(lg, 1.0, None, 0.7)).sum()


def _filtered(logits, temperature, top_k, top_p):
    """The logits _sample draws from, rebuilt the same way it does."""
    lg = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(lg, top_k)
        lg[lg < v[:, [-1]]] = float("-inf")
    return top_p_filter(lg, top_p)


def test_top_p_one_samples_exactly_like_no_top_p():
    model = tiny_model(seed=7)
    prompt = random_ids(3, seed=7)
    torch.manual_seed(11)
    plain = model.generate(prompt, 30)
    torch.manual_seed(11)
    assert torch.equal(model.generate(prompt, 30, top_p=1.0), plain)


def test_generate_only_picks_tokens_inside_the_nucleus():
    """Replaying a top_p sample step by step, every chosen token was in that step's nucleus."""
    model = tiny_model(seed=8)
    prompt = random_ids(2, seed=8)
    torch.manual_seed(3)
    out = model.generate(prompt, 40, temperature=1.3, top_p=0.6)
    outside_plain = 0
    with torch.no_grad():
        for t in range(prompt.size(1), out.size(1)):
            logits = model(out[:, max(0, t - TINY.block_size):t])[0][:, -1] / 1.3
            allowed = torch.isfinite(top_p_filter(logits, 0.6))       # (B, V)
            assert allowed.gather(1, out[:, t:t + 1]).all()
            outside_plain += (~allowed).sum().item()
    assert outside_plain > 0  # the filter really removed tokens along the way


def test_cached_generate_with_top_p_matches_within_the_window():
    model = tiny_model(seed=9)
    prompt = random_ids(4, seed=9)
    torch.manual_seed(4)
    plain = model.generate(prompt, TINY.block_size - 4, top_p=0.8)
    torch.manual_seed(4)
    cached = model.generate(prompt, TINY.block_size - 4, top_p=0.8, use_cache=True)
    assert torch.equal(cached, plain)


def run_sample(*extra):
    return subprocess.run([sys.executable, os.path.join(ROOT, "sample.py"), "--tokens", "100", "--seed", "3", *extra],
                          capture_output=True, text=True, cwd=ROOT)


def test_sample_script_takes_top_p():
    res = run_sample("--top-p", "0.9", "--kv-cache")
    assert res.returncode == 0, res.stderr
    text = res.stdout.split("\n", 2)[2]
    assert len(text) == 102  # the newline prompt, 100 characters, then print's newline
    assert run_sample("--top-p", "0.9", "--kv-cache").stdout == res.stdout  # same seed, same text


def test_sample_script_refuses_a_bad_top_p():
    res = run_sample("--top-p", "0")
    assert res.returncode == 2
    assert "top_p must be in (0, 1]" in res.stderr
