import os

import pytest
import torch

from legacy import LegacyGPT, split_state_dict
from model import GPT, GPTConfig, KVCache, MultiHeadAttention, upgrade_state_dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "checkpoints", "ckpt.pt")

TINY = GPTConfig(vocab_size=11, block_size=16, n_embd=24, n_head=3, n_layer=2, dropout=0.0)


def random_ids(config, B=2, T=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(config.vocab_size, (B, T or config.block_size), generator=g)


def test_attention_is_one_fused_linear():
    sa = MultiHeadAttention(TINY)
    assert sa.qkv.weight.shape == (3 * TINY.n_embd, TINY.n_embd)
    assert sa.qkv.bias is None
    keys = set(GPT(TINY).state_dict())
    assert "blocks.0.sa.qkv.weight" in keys
    assert not any(".heads." in k or k.endswith("tril") for k in keys)


def test_fused_matches_per_head_loop():
    torch.manual_seed(0)
    old = LegacyGPT(TINY).eval()
    new = GPT(TINY).eval()
    new.load_state_dict(old.state_dict())  # old per-head layout, converted on load

    idx = random_ids(TINY)
    with torch.no_grad():
        old_logits, old_loss = old(idx, idx)
        new_logits, new_loss = new(idx, idx)
    torch.testing.assert_close(new_logits, old_logits, rtol=0, atol=1e-5)
    torch.testing.assert_close(new_loss, old_loss, rtol=0, atol=1e-6)


def test_upgrade_round_trip_and_idempotent():
    torch.manual_seed(1)
    fused = GPT(TINY).state_dict()
    legacy = split_state_dict(fused, TINY.n_head, TINY.n_layer)
    upgraded = upgrade_state_dict(legacy, TINY.n_head, TINY.n_layer)
    assert upgraded.keys() == fused.keys()
    for k in fused:
        assert torch.equal(upgraded[k], fused[k]), k
    # Already-fused state dicts pass through untouched.
    again = upgrade_state_dict(fused, TINY.n_head, TINY.n_layer)
    assert all(torch.equal(again[k], fused[k]) for k in fused)


def test_upgrade_does_not_modify_the_callers_dict():
    legacy = LegacyGPT(TINY).state_dict()
    before = set(legacy)
    GPT(TINY).load_state_dict(legacy)
    assert set(legacy) == before


def test_new_checkpoints_round_trip(tmp_path):
    torch.manual_seed(2)
    a = GPT(TINY).eval()
    path = tmp_path / "ckpt.pt"
    torch.save({"model": a.state_dict()}, path)
    b = GPT(TINY).eval()
    b.load_state_dict(torch.load(path, map_location="cpu")["model"])
    idx = random_ids(TINY)
    with torch.no_grad():
        torch.testing.assert_close(b(idx)[0], a(idx)[0], rtol=0, atol=0)


def test_causal_mask_hides_the_future():
    torch.manual_seed(3)
    model = GPT(TINY).eval()
    idx = random_ids(TINY, B=1)
    changed = idx.clone()
    changed[0, 10:] = (changed[0, 10:] + 1) % TINY.vocab_size
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(changed)
    torch.testing.assert_close(a[:, :10], b[:, :10], rtol=0, atol=0)
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_shorter_than_block_and_generate():
    torch.manual_seed(4)
    model = GPT(TINY).eval()
    idx = random_ids(TINY, B=3, T=5)
    logits, loss = model(idx)
    assert logits.shape == (3, 5, TINY.vocab_size) and loss is None
    out = model.generate(idx, max_new_tokens=TINY.block_size + 4, top_k=5)
    assert out.shape == (3, 5 + TINY.block_size + 4)


def test_greedy_decoding_temperature_zero():
    torch.manual_seed(5)
    model = GPT(TINY).eval()
    idx = random_ids(TINY, B=2, T=4)

    # Deterministic generation across multiple calls
    out1 = model.generate(idx, max_new_tokens=8, temperature=0.0)
    out2 = model.generate(idx, max_new_tokens=8, temperature=0.0)
    assert torch.equal(out1, out2)

    # Matches step-by-step argmax manually
    curr = idx.clone()
    for _ in range(8):
        logits, _ = model(curr[:, -TINY.block_size:])
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        curr = torch.cat((curr, next_token), dim=1)
    assert torch.equal(out1, curr)

    # Works with int 0 and kv_cache
    out_cached = model.generate(idx, max_new_tokens=8, temperature=0, use_cache=True)
    assert torch.equal(out1, out_cached)


def test_temperature_validation():
    model = GPT(TINY).eval()
    idx = random_ids(TINY, B=1, T=4)
    with pytest.raises(ValueError, match="temperature must be non-negative"):
        model.generate(idx, max_new_tokens=2, temperature=-0.5)
    with pytest.raises(ValueError, match="temperature must be non-negative"):
        GPT._sample(torch.randn(2, TINY.vocab_size), temperature=-1.0, top_k=None)
    for invalid_temp in ("0.8", None, [1.0], True, False):
        with pytest.raises(TypeError, match="temperature must be a float or integer"):
            model.generate(idx, max_new_tokens=2, temperature=invalid_temp)
        with pytest.raises(TypeError, match="temperature must be a float or integer"):
            GPT._sample(torch.randn(2, TINY.vocab_size), temperature=invalid_temp, top_k=None)


def test_top_k_validation():
    model = GPT(TINY).eval()
    idx = random_ids(TINY, B=1, T=4)
    for invalid_k in (0, -1, -5):
        with pytest.raises(ValueError, match="top_k must be positive"):
            model.generate(idx, max_new_tokens=2, top_k=invalid_k)
        with pytest.raises(ValueError, match="top_k must be positive"):
            GPT._sample(torch.randn(2, TINY.vocab_size), temperature=1.0, top_k=invalid_k)


def test_top_p_validation():
    model = GPT(TINY).eval()
    idx = random_ids(TINY, B=1, T=4)
    for invalid_p in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError, match="top_p must be in"):
            model.generate(idx, max_new_tokens=2, top_p=invalid_p)
        with pytest.raises(ValueError, match="top_p must be in"):
            GPT._sample(torch.randn(2, TINY.vocab_size), temperature=1.0, top_k=None, top_p=invalid_p)


def test_max_new_tokens_validation():
    model = GPT(TINY).eval()
    idx = random_ids(TINY, B=1, T=4)
    with pytest.raises(ValueError, match="max_new_tokens must be non-negative"):
        model.generate(idx, max_new_tokens=-1)
    # Zero is allowed and returns idx unchanged
    out = model.generate(idx, max_new_tokens=0)
    assert torch.equal(out, idx)


def test_generate_idx_validation():
    model = GPT(TINY).eval()
    valid_idx = random_ids(TINY, B=1, T=4)

    # Invalid type
    for non_tensor in ([1, 2, 3], [[1, 2, 3]], "hello", 42):
        with pytest.raises(TypeError, match="idx must be a torch.Tensor"):
            model.generate(non_tensor, max_new_tokens=2)

    # Invalid rank (must be 2D)
    with pytest.raises(ValueError, match="idx must be a 2D tensor"):
        model.generate(torch.tensor([1, 2, 3]), max_new_tokens=2)
    with pytest.raises(ValueError, match="idx must be a 2D tensor"):
        model.generate(valid_idx.unsqueeze(0), max_new_tokens=2)

    # Invalid length (empty context)
    with pytest.raises(ValueError, match="idx context cannot be empty"):
        model.generate(torch.empty((1, 0), dtype=torch.long), max_new_tokens=2)

    # Invalid dtype (must be integer tensor)
    with pytest.raises(TypeError, match="idx must be an integer tensor"):
        model.generate(torch.randn(1, 4), max_new_tokens=2)
    with pytest.raises(TypeError, match="idx must be an integer tensor"):
        model.generate(torch.ones((1, 4), dtype=torch.bool), max_new_tokens=2)

    # Other integer types (e.g. int32) are accepted and generate tokens successfully
    out = model.generate(valid_idx.to(torch.int32), max_new_tokens=2)
    assert out.shape == (1, 6)


def test_forward_validation():
    model = GPT(TINY).eval()
    valid_idx = random_ids(TINY, B=2, T=4)

    # idx: Invalid type
    for non_tensor in ([1, 2, 3], [[1, 2, 3]], "hello", 42):
        with pytest.raises(TypeError, match="idx must be a torch.Tensor"):
            model(non_tensor)

    # idx: Invalid rank (must be 2D)
    with pytest.raises(ValueError, match="idx must be a 2D tensor"):
        model(torch.tensor([1, 2, 3]))
    with pytest.raises(ValueError, match="idx must be a 2D tensor"):
        model(valid_idx.unsqueeze(0))

    # idx: Invalid length (empty sequence)
    with pytest.raises(ValueError, match="idx sequence length must be at least 1"):
        model(torch.empty((2, 0), dtype=torch.long))

    # idx: Exceeding block_size
    with pytest.raises(AssertionError, match="exceeds block_size"):
        model(random_ids(TINY, B=1, T=TINY.block_size + 1))

    # idx with cache exceeding block_size
    cache = KVCache(TINY.n_layer)
    model(random_ids(TINY, B=1, T=TINY.block_size), cache=cache)
    with pytest.raises(AssertionError, match="exceeds block_size"):
        model(random_ids(TINY, B=1, T=1), cache=cache)

    # idx: Invalid dtype (must be integer tensor)
    with pytest.raises(TypeError, match="idx must be an integer tensor"):
        model(torch.randn(2, 4))
    with pytest.raises(TypeError, match="idx must be an integer tensor"):
        model(torch.ones((2, 4), dtype=torch.bool))

    # targets: Invalid type
    for non_tensor in ([1, 2, 3], "targets", 42):
        with pytest.raises(TypeError, match="targets must be a torch.Tensor"):
            model(valid_idx, targets=non_tensor)

    # targets: Invalid rank
    with pytest.raises(ValueError, match="targets must be a 2D tensor"):
        model(valid_idx, targets=torch.tensor([1, 2, 3]))
    with pytest.raises(ValueError, match="targets must be a 2D tensor"):
        model(valid_idx, targets=valid_idx.unsqueeze(0))

    # targets: Shape mismatch
    with pytest.raises(ValueError, match="targets shape .* does not match idx shape"):
        model(valid_idx, targets=random_ids(TINY, B=2, T=3))
    with pytest.raises(ValueError, match="targets shape .* does not match idx shape"):
        model(valid_idx, targets=random_ids(TINY, B=1, T=4))

    # targets: Invalid dtype
    with pytest.raises(TypeError, match="targets must be an integer tensor"):
        model(valid_idx, targets=torch.randn(2, 4))
    with pytest.raises(TypeError, match="targets must be an integer tensor"):
        model(valid_idx, targets=torch.ones((2, 4), dtype=torch.bool))

    # Valid int32 idx and targets work and return loss
    logits, loss = model(valid_idx.to(torch.int32), targets=valid_idx.to(torch.int32))
    assert logits.shape == (2, 4, TINY.vocab_size)
    assert loss is not None and not torch.isnan(loss)


def test_gptconfig_validation():
    # Valid configuration instantiates without error
    config = GPTConfig(vocab_size=10, block_size=16, n_embd=32, n_head=4, n_layer=2)
    assert config.vocab_size == 10

    # Invalid vocab_size
    with pytest.raises(ValueError, match="vocab_size must be a positive integer"):
        GPTConfig(vocab_size=0)
    with pytest.raises(ValueError, match="vocab_size must be a positive integer"):
        GPTConfig(vocab_size=-5)

    # Invalid block_size
    with pytest.raises(ValueError, match="block_size must be a positive integer"):
        GPTConfig(block_size=0)

    # Invalid n_embd and head divisibility
    with pytest.raises(ValueError, match="n_embd must be a positive integer"):
        GPTConfig(n_embd=0)
    with pytest.raises(ValueError, match="n_embd.*must be divisible by n_head"):
        GPTConfig(n_embd=33, n_head=4)

    # Invalid n_head
    with pytest.raises(ValueError, match="n_head must be a positive integer"):
        GPTConfig(n_head=0)

    # Invalid n_layer
    with pytest.raises(ValueError, match="n_layer must be a positive integer"):
        GPTConfig(n_layer=-1)

    # Invalid dropout
    with pytest.raises(ValueError, match=r"dropout must be in \[0.0, 1.0\)"):
        GPTConfig(dropout=-0.1)
    with pytest.raises(ValueError, match=r"dropout must be in \[0.0, 1.0\)"):
        GPTConfig(dropout=1.0)

    # Invalid tie_weights type
    with pytest.raises(TypeError, match="tie_weights must be a boolean"):
        GPTConfig(tie_weights="true")

    # Invalid pos_emb
    with pytest.raises(AssertionError, match="pos_emb must be one of"):
        GPTConfig(pos_emb="invalid")


def test_parameter_count_unchanged():
    # Fusing q/k/v only regroups weights: the count must match the per-head model.
    assert GPT(TINY).num_params() == LegacyGPT(TINY).num_params()


@pytest.mark.skipif(not os.path.exists(CKPT), reason="trained checkpoint not present")
def test_committed_checkpoint_still_loads():
    ckpt = torch.load(CKPT, map_location="cpu")
    assert any(".heads." in k for k in ckpt["model"]), "expected the original per-head checkpoint"
    config = GPTConfig(**ckpt["model_config"])

    new = GPT(config).eval()
    new.load_state_dict(ckpt["model"])  # strict: every key must be accounted for
    old = LegacyGPT(config).eval()
    old.load_state_dict(ckpt["model"])

    assert new.num_params() == 816_705
    idx = random_ids(config, B=4)
    with torch.no_grad():
        torch.testing.assert_close(new(idx)[0], old(idx)[0], rtol=0, atol=1e-5)
