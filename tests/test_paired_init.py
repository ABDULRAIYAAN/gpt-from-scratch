"""Paired starting weights (model.paired_init_, train.py --paired-init).

With the ordinary init a grouped-query model and the baseline share only the seed number: the
smaller attention projection takes fewer numbers from the random generator, so every later
weight and every batch differ. Paired init keys each weight by its name, so two models of
different shapes start from the same weights wherever they have the same weight, and train.py
reseeds after building the model, so they see the same batches and dropout masks too.
"""

import os
import sys

import pytest
import torch
import torch.nn as nn

import train
from data import get_batch as data_get_batch
from model import GPT, GPTConfig, paired_init_

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SMALL = dict(vocab_size=65, block_size=64, n_embd=128, n_head=4, n_layer=4, dropout=0.1)


def build(seed=1337, global_seed=0, **kw):
    torch.manual_seed(global_seed)  # what the ordinary init would draw from
    return paired_init_(GPT(GPTConfig(**{**SMALL, **kw})), seed)


def weights(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def test_paired_init_depends_on_the_seed_and_not_on_the_global_generator():
    a = weights(build(seed=1337, global_seed=0))
    b = weights(build(seed=1337, global_seed=99))
    c = weights(build(seed=1, global_seed=0))
    assert all(torch.equal(a[k], b[k]) for k in a)
    for k in a:  # every random weight changes with the seed; biases and LayerNorm don't
        if k.endswith(".weight") and "ln" not in k:
            assert not torch.equal(a[k], c[k]), k


def test_paired_init_draws_from_the_ordinary_distribution():
    model = build(pos_emb="learned")
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            w = module.weight
            assert abs(w.mean().item()) < 0.002 and w.std().item() == pytest.approx(0.02, rel=0.05), name
            if getattr(module, "bias", None) is not None:
                assert torch.count_nonzero(module.bias) == 0, name
        elif isinstance(module, nn.LayerNorm):
            assert torch.all(module.weight == 1) and torch.all(module.bias == 0), name
    # every query, key and value head is a fresh draw, not a copy of another one
    qkv = model.blocks[0].sa.qkv.weight
    heads = qkv.view(12, 32, 128)
    for i in range(12):
        for j in range(i):
            assert not torch.equal(heads[i], heads[j])


@pytest.mark.parametrize("pos_emb", ["learned", "rope"])
@pytest.mark.parametrize("n_kv_head", [1, 2])
def test_a_grouped_model_starts_from_the_baselines_weights(pos_emb, n_kv_head):
    base = weights(build(pos_emb=pos_emb))
    grouped = weights(build(pos_emb=pos_emb, n_kv_head=n_kv_head))
    assert base.keys() == grouped.keys()
    differ = [k for k in base if base[k].shape != grouped[k].shape or not torch.equal(base[k], grouped[k])]
    assert differ == [f"blocks.{l}.sa.qkv.weight" for l in range(4)]  # only the projection with fewer rows

    C, H, group = 128, 32, 4 // n_kv_head
    for l in range(4):
        b, g = base[f"blocks.{l}.sa.qkv.weight"], grouped[f"blocks.{l}.sa.qkv.weight"]
        assert g.shape == (C + 2 * n_kv_head * H, C)
        assert torch.equal(g[:C], b[:C])  # every query head
        for part in range(2):  # keys, then values
            for kv in range(n_kv_head):
                # key/value head kv is the baseline's head kv * group, the first query head it serves
                start_g = C + part * n_kv_head * H + kv * H
                start_b = C + part * C + kv * group * H
                assert torch.equal(g[start_g:start_g + H], b[start_b:start_b + H])


def test_one_key_value_head_per_query_head_is_the_baseline():
    a, b = weights(build()), weights(build(n_kv_head=4))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_tied_weights_are_drawn_once_as_the_embedding():
    tied = build(tie_weights=True)
    assert tied.lm_head.weight is tied.token_embedding_table.weight
    untied = build()
    assert torch.equal(tied.token_embedding_table.weight, untied.token_embedding_table.weight)


def test_paired_init_returns_the_model_and_changes_it_in_place():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**SMALL))
    before = model.lm_head.weight.clone()
    assert paired_init_(model, 5) is model
    assert not torch.equal(before, model.lm_head.weight)


def run_train(monkeypatch, tmp_path, name, extra):
    """Run train.main() in this process and record every batch and the generator state at each draw."""
    data = tmp_path / "tiny.txt"
    if not data.exists():
        data.write_text("To be, or not to be, that is the question.\n" * 40, encoding="utf-8")
    drawn = []
    real = data_get_batch  # not train.get_batch, which an earlier run in the test may have replaced

    def recording(*args, **kwargs):
        drawn.append(torch.get_rng_state().clone())
        xb, yb = real(*args, **kwargs)
        drawn.append(xb.clone())
        return xb, yb

    monkeypatch.setattr(train, "get_batch", recording)
    out = tmp_path / name
    # The small preset's dropout (0.1) stays on, so the batches after the first step only match
    # if both runs also drew the same dropout masks.
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--config", "small", "--device", "cpu", "--max-iters", "6", "--eval-interval", "3",
        "--eval-iters", "2", "--batch-size", "4", "--block-size", "8", "--n-embd", "16", "--n-head", "2",
        "--n-layer", "1", "--pos-emb", "rope", "--no-full-eval", "--data", str(data), "--out", str(out), *extra,
    ])
    train.main()
    return drawn, torch.load(out / "final.pt", map_location="cpu", weights_only=False)


def test_paired_runs_of_different_shapes_draw_the_same_batches(monkeypatch, tmp_path):
    base, base_ckpt = run_train(monkeypatch, tmp_path, "base", ["--paired-init"])
    mqa, mqa_ckpt = run_train(monkeypatch, tmp_path, "mqa", ["--paired-init", "--n-kv-head", "1"])
    assert len(base) == len(mqa) > 2
    assert all(torch.equal(a, b) for a, b in zip(base, mqa))
    assert base_ckpt["paired_init"] and mqa_ckpt["paired_init"]
    assert mqa_ckpt["model_config"]["n_kv_head"] == 1

    # Without it the grouped model's smaller projection shifts the generator, and the batches differ.
    plain, plain_ckpt = run_train(monkeypatch, tmp_path, "plain", [])
    plain_mqa, _ = run_train(monkeypatch, tmp_path, "plain_mqa", ["--n-kv-head", "1"])
    assert not torch.equal(plain[1], plain_mqa[1])
    assert plain_ckpt["paired_init"] is False


def test_paired_init_starts_training_from_the_paired_weights(monkeypatch, tmp_path):
    # With no steps at all, final.pt is exactly the paired starting point.
    _, ckpt = run_train(monkeypatch, tmp_path, "zero", ["--paired-init", "--max-iters", "0", "--seed", "7"])
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    expected = paired_init_(GPT(GPTConfig(**ckpt["model_config"])), 7)
    a, b = model.state_dict(), expected.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_resume_refuses_to_mix_paired_and_ordinary_init():
    now = {"paired_init": True, "seed": 1}
    assert train.settings_mismatch({"seed": 1}, now) == [  # resume files from before the flag
        f"  paired_init: False in {train.RESUME_FILE}, True now"]
    assert train.settings_mismatch({"seed": 1}, {"paired_init": False, "seed": 1}) == []
