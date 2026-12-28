import os
import subprocess
import sys

import pytest
import torch

from export_web import weights_blob
from model import GPT, GPTConfig, KVCache
from train import RESUME_FILE, settings_mismatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINTS = [os.path.join(ROOT, "checkpoints", name) for name in ("rope.pt", "ckpt.pt")]


def tiny(n_kv_head=None, pos_emb="rope", seed=0, n_head=4, block_size=12):
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=11, block_size=block_size, n_embd=32, n_head=n_head, n_layer=2, dropout=0.0,
                    pos_emb=pos_emb, n_kv_head=n_kv_head)
    return GPT(cfg).eval()


def ungrouped_copy(model):
    """An ordinary multi-head model that does exactly what a grouped one does: every query head
    gets its own copy of its group's key and value rows, so the (3C, C) qkv weight of the
    ungrouped layout reproduces the shared heads by hand."""
    cfg = model.config
    C, H, nh, nkv = cfg.n_embd, cfg.n_embd // cfg.n_head, cfg.n_head, cfg.kv_heads
    plain = GPT(GPTConfig(**{**vars(cfg), "n_kv_head": None})).eval()
    sd = dict(model.state_dict())
    for l in range(cfg.n_layer):
        w = sd[f"blocks.{l}.sa.qkv.weight"]                      # (C + 2 nkv H, C)
        q, k, v = w.split([C, nkv * H, nkv * H])
        k = k.view(nkv, H, C).repeat_interleave(nh // nkv, dim=0).reshape(C, C)  # head h gets kv head h // group
        v = v.view(nkv, H, C).repeat_interleave(nh // nkv, dim=0).reshape(C, C)
        sd[f"blocks.{l}.sa.qkv.weight"] = torch.cat([q, k, v])  # (3C, C)
    plain.load_state_dict(sd)
    return plain


def test_default_is_plain_multi_head_attention():
    # None and n_kv_head = n_head build the same layers from the same random draws, so a seed
    # gives the same weights and outputs it gave before grouped-query attention existed.
    a, b = tiny(None), tiny(4)
    assert a.config.kv_heads == b.config.kv_heads == 4
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert sa["blocks.0.sa.qkv.weight"].shape == (3 * 32, 32)
    x = torch.randint(0, 11, (2, 12))
    assert torch.equal(a(x)[0], b(x)[0])


@pytest.mark.parametrize("path", CHECKPOINTS)
def test_committed_checkpoints_load_as_before(path):
    if not os.path.exists(path):
        pytest.skip("checkpoint not present")
    ckpt = torch.load(path, map_location="cpu")
    assert "n_kv_head" not in ckpt["model_config"]     # saved before the option existed
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])               # strict: every key and shape matches
    assert model.config.n_kv_head is None and model.config.kv_heads == model.config.n_head


@pytest.mark.parametrize("pos_emb", ["learned", "rope"])
@pytest.mark.parametrize("n_kv_head", [1, 2])
def test_grouped_heads_match_copying_the_shared_heads_by_hand(n_kv_head, pos_emb):
    model = tiny(n_kv_head, pos_emb, seed=n_kv_head)
    plain = ungrouped_copy(model)
    x = torch.randint(0, 11, (3, 12))
    torch.testing.assert_close(model(x)[0], plain(x)[0], rtol=0, atol=1e-5)


@pytest.mark.parametrize("n_kv_head", [1, 2, 4])
def test_parameters_and_cache_shrink_with_the_key_value_heads(n_kv_head):
    model = tiny(n_kv_head)
    C, H = 32, 8
    w = model.state_dict()["blocks.0.sa.qkv.weight"]
    assert w.shape == (C + 2 * n_kv_head * H, C)
    # Each layer saves 2 (nh - nkv) H rows of C weights against plain attention.
    assert tiny(None).num_params() - model.num_params() == 2 * 2 * (4 - n_kv_head) * H * C
    cache = KVCache(model.config.n_layer)
    model(torch.randint(0, 11, (2, 5)), cache=cache)
    for l in range(model.config.n_layer):
        assert cache.k[l].shape == cache.v[l].shape == (2, n_kv_head, 5, H)   # (B, nkv, t, H)


@pytest.mark.parametrize("pos_emb", ["learned", "rope"])
def test_cached_steps_match_the_full_forward_pass(pos_emb):
    model = tiny(2, pos_emb, seed=5)
    x = torch.randint(0, 11, (2, 12))
    full, _ = model(x)
    cache = KVCache(model.config.n_layer)
    steps = torch.cat([model(x[:, t : t + 1], cache=cache)[0] for t in range(12)], dim=1)
    torch.testing.assert_close(steps, full, rtol=0, atol=1e-5)
    # Past the window, cached sampling goes on as it does without grouping (it slides for rope).
    torch.manual_seed(1)
    out = model.generate(x[:, :3], 30, temperature=0.0, use_cache=True)
    assert out.shape == (2, 33)
    if pos_emb == "rope":
        # A sliding cache is exact while the window holds the whole text, so greedy
        # decoding agrees with the uncached loop for the first 12 - 3 new tokens.
        plain = model.generate(x[:, :3], 9, temperature=0.0)
        assert torch.equal(out[:, :12], plain)


@pytest.mark.parametrize("bad", [0, -2, 3, 1.5, True, "2"])
def test_bad_key_value_head_counts_are_refused(bad):
    with pytest.raises(ValueError, match="n_kv_head"):
        GPTConfig(n_embd=32, n_head=4, n_kv_head=bad)


def test_the_browser_export_keeps_old_pages_the_same():
    """Only a grouped model's export names n_kv_head (test_web_gqa.py covers grouped pages)."""
    for n in (None, 4):  # explicitly one key/value head per query head is ordinary attention
        blob = weights_blob(tiny(n), {"type": "char", "chars": list("abcdefghijk")}, 0, 0.0)
        assert "n_kv_head" not in blob["config"]
        assert blob["tensors"]["blocks.0.sa.qkv.weight"]["shape"] == [96, 32]
    assert weights_blob(tiny(2), {"type": "char", "chars": list("abcdefghijk")}, 0, 0.0)["config"]["n_kv_head"] == 2


def test_resume_files_from_before_the_option_match_a_plain_run():
    old = {"pos_emb": "rope", "seed": 1}
    assert settings_mismatch(old, {"pos_emb": "rope", "seed": 1, "n_kv_head": None}) == []
    assert settings_mismatch(old, {"pos_emb": "rope", "seed": 1, "n_kv_head": 2}) == [
        f"  n_kv_head: None in {RESUME_FILE}, 2 now"]


def test_train_saves_a_grouped_model_and_refuses_a_bad_count(tmp_path):
    data = tmp_path / "tiny.txt"
    data.write_text("To be, or not to be, that is the question.\n" * 40, encoding="utf-8")
    base = [sys.executable, os.path.join(ROOT, "train.py"), "--config", "small", "--data", str(data),
            "--device", "cpu", "--max-iters", "4", "--eval-interval", "2", "--eval-iters", "2",
            "--batch-size", "4", "--block-size", "8", "--n-embd", "16", "--n-head", "4", "--n-layer", "1",
            "--pos-emb", "rope", "--no-full-eval"]
    out = tmp_path / "run"
    result = subprocess.run(base + ["--out", str(out), "--n-kv-head", "2"], capture_output=True, text=True,
                            cwd=tmp_path, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "2 key/value heads for 4 query heads" in result.stdout
    ckpt = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
    assert ckpt["model_config"]["n_kv_head"] == 2
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    assert model.state_dict()["blocks.0.sa.qkv.weight"].shape == (16 + 2 * 2 * 4, 16)

    bad = subprocess.run(base + ["--out", str(tmp_path / "bad"), "--n-kv-head", "3"], capture_output=True,
                         text=True, cwd=tmp_path, timeout=120)
    assert bad.returncode != 0 and "--n-kv-head must be a positive divisor of n_head (4)" in bad.stderr
    assert "Traceback" not in bad.stderr
