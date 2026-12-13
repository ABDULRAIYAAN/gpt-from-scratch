import os
import subprocess
import sys

import pytest
import torch

from model import GPT, GPTConfig
from train import RESUME_FILE, decay_groups, make_optimizer, settings_mismatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def small(**kw):
    """The `small` preset's shape (65 characters, 4 layers, 128 wide), rotary by default."""
    cfg = dict(vocab_size=65, block_size=64, n_embd=128, n_head=4, n_layer=4, dropout=0.1, pos_emb="rope")
    torch.manual_seed(0)
    return GPT(GPTConfig(**{**cfg, **kw}))


def ids(params):
    return {id(p) for p in params}


@pytest.mark.parametrize("pos_emb", ["rope", "learned"])
def test_decay_groups_split_matrices_from_biases_and_layernorm(pos_emb):
    model = small(pos_emb=pos_emb)
    decay, no_decay = decay_groups(model)
    # Every parameter lands in exactly one group.
    assert ids(decay).isdisjoint(ids(no_decay))
    assert ids(decay) | ids(no_decay) == ids(model.parameters())
    assert all(p.dim() >= 2 for p in decay) and all(p.dim() == 1 for p in no_decay)
    # By name: Linear weights and embedding tables are decayed; biases and LayerNorm are not.
    names = {id(p): n for n, p in model.named_parameters()}
    for p in no_decay:
        assert names[id(p)].endswith(".bias") or ".ln" in names[id(p)] or names[id(p)].startswith("ln_f")
    assert "token_embedding_table.weight" in {names[id(p)] for p in decay}
    assert ("position_embedding_table.weight" in {names[id(p)] for p in decay}) == (pos_emb == "learned")
    # The 1-D parameters of the small model: per block two LayerNorms (2 x 2 x 128) and the
    # attention projection and two MLP biases (128 + 512 + 128; the qkv Linear has no bias),
    # then ln_f (2 x 128) and the output bias (65).
    n_no_decay = 4 * (2 * 2 * 128 + 128 + 512 + 128) + 2 * 128 + 65
    assert sum(p.numel() for p in no_decay) == n_no_decay == 5_441
    assert sum(p.numel() for p in decay) == model.num_params() - n_no_decay


def test_a_tied_matrix_is_decayed_once():
    model = small(tie_weights=True)
    decay, _ = decay_groups(model)
    tied = model.token_embedding_table.weight
    assert model.lm_head.weight is tied
    assert sum(p is tied for p in decay) == 1
    assert sum(p.numel() for p in decay) + 5_441 == model.num_params() == 800_193


def test_the_default_optimizer_is_the_one_every_checkpoint_was_trained_with():
    # No --weight-decay: one group, PyTorch's 0.01 on everything, LayerNorm and biases included.
    model = small()
    opt = make_optimizer(model, 1e-3)
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["weight_decay"] == 0.01
    assert ids(opt.param_groups[0]["params"]) == ids(model.parameters())

    # And it trains exactly like the line it replaced, step for step.
    a, b = small(), small()
    opt_a = make_optimizer(a, 1e-3)
    opt_b = torch.optim.AdamW(b.parameters(), lr=1e-3)
    x = torch.randint(0, 65, (2, 16), generator=torch.Generator().manual_seed(1))
    for _ in range(3):
        for model, opt in ((a, opt_a), (b, opt_b)):
            torch.manual_seed(2)  # the same dropout masks for both
            _, loss = model(x, x)
            opt.zero_grad()
            loss.backward()
            opt.step()
    for (na, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(pa, pb), na


def test_weight_decay_shrinks_only_the_matrices():
    # With a zero gradient Adam's own update is zero, so all that's left of one AdamW step is the
    # decoupled decay: every decayed weight is multiplied by (1 - lr * weight_decay).
    model = small()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    lr, wd = 1e-3, 0.1
    opt = make_optimizer(model, lr, wd)
    assert [g["weight_decay"] for g in opt.param_groups] == [wd, 0.0]
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    for n, p in model.named_parameters():
        if p.dim() >= 2:
            assert torch.allclose(p, before[n] * (1 - lr * wd), rtol=0, atol=1e-9), n
            assert not torch.equal(p, before[n]), n
        else:
            assert torch.equal(p, before[n]), n  # LayerNorm gains stay exactly 1, biases exactly 0


def test_train_uses_and_saves_the_weight_decay(tmp_path):
    data = tmp_path / "tiny.txt"
    data.write_text("To be, or not to be, that is the question.\n" * 40, encoding="utf-8")
    base = [
        sys.executable, os.path.join(ROOT, "train.py"), "--config", "small", "--data", str(data),
        "--device", "cpu", "--max-iters", "6", "--eval-interval", "3", "--eval-iters", "2",
        "--batch-size", "4", "--block-size", "8", "--n-embd", "16", "--n-head", "2", "--n-layer", "1",
        "--pos-emb", "rope", "--no-full-eval",
    ]
    runs = {}
    for name, extra in (("default", []), ("wd", ["--weight-decay", "0.5"])):
        out = tmp_path / name
        result = subprocess.run([*base, "--out", str(out), *extra], capture_output=True, text=True,
                                cwd=tmp_path, timeout=120)
        assert result.returncode == 0, result.stderr
        runs[name] = (result.stdout, torch.load(out / "final.pt", map_location="cpu", weights_only=False))

    stdout, ckpt = runs["wd"]
    assert ckpt["weight_decay"] == 0.5
    # 1 layer, 16 wide, rotary: the 1-D parameters are 2 x 2 x 16 for the block's LayerNorms,
    # 16 + 64 + 16 biases, 2 x 16 for ln_f and one output bias per character in the text.
    vocab = len(set(data.read_text(encoding="utf-8")))
    n_no_decay = 2 * 2 * 16 + 16 + 64 + 16 + 2 * 16 + vocab
    n_decay = sum(v.numel() for v in ckpt["model"].values()) - n_no_decay
    assert (f"weight decay: 0.5 on {n_decay:,} weight-matrix parameters, "
            f"none on {n_no_decay:,} bias and LayerNorm parameters") in stdout

    stdout, ckpt = runs["default"]
    assert ckpt["weight_decay"] is None and "weight decay:" not in stdout
    # Same seed and batches, so the only difference between the two runs is the decay.
    assert not torch.equal(runs["default"][1]["model"]["blocks.0.sa.qkv.weight"],
                           runs["wd"][1]["model"]["blocks.0.sa.qkv.weight"])


def test_decay_all_at_001_is_exactly_the_default_optimizer():
    # --weight-decay 0.01 --decay-all is the default spelled out: one group, 0.01 on everything.
    # So the ablation runs differ from the committed recipe only in what they change.
    a, b = small(), small()
    opt_a = make_optimizer(a, 1e-3, 0.01, decay_all=True)
    opt_b = make_optimizer(b, 1e-3)
    assert len(opt_a.param_groups) == 1 and opt_a.param_groups[0]["weight_decay"] == 0.01
    assert ids(opt_a.param_groups[0]["params"]) == ids(a.parameters())
    x = torch.randint(0, 65, (2, 16), generator=torch.Generator().manual_seed(1))
    for _ in range(3):
        for model, opt in ((a, opt_a), (b, opt_b)):
            torch.manual_seed(2)
            _, loss = model(x, x)
            opt.zero_grad()
            loss.backward()
            opt.step()
    for (na, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(pa, pb), na


def test_decay_all_shrinks_layernorm_and_biases_too():
    model = small()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith(".bias"):
                p.fill_(0.5)  # biases start at 0, where shrinking can't be seen
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    lr, wd = 1e-3, 0.1
    opt = make_optimizer(model, lr, wd, decay_all=True)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    for n, p in model.named_parameters():
        assert torch.allclose(p, before[n] * (1 - lr * wd), rtol=0, atol=1e-9), n
        assert not torch.equal(p, before[n]), n  # LayerNorm gains go from 1 to 0.9999, biases shrink


def test_decay_all_needs_an_amount():
    with pytest.raises(ValueError, match="weight_decay"):
        make_optimizer(small(), 1e-3, None, decay_all=True)


def test_resume_files_from_before_decay_all_still_match():
    # A resume.pt written before --decay-all has no such setting; it decayed matrices only (or used
    # the default), which is decay_all=False, so the same command can still carry it on.
    old = {"pos_emb": "rope", "weight_decay": 0.1}
    assert settings_mismatch(old, {**old, "decay_all": False}) == []
    assert settings_mismatch(old, {**old, "decay_all": True}) == [f"  decay_all: False in {RESUME_FILE}, True now"]


def test_train_decays_everything_with_decay_all(tmp_path):
    data = tmp_path / "tiny.txt"
    data.write_text("To be, or not to be, that is the question.\n" * 40, encoding="utf-8")
    base = [
        sys.executable, os.path.join(ROOT, "train.py"), "--config", "small", "--data", str(data),
        "--device", "cpu", "--max-iters", "6", "--eval-interval", "3", "--eval-iters", "2",
        "--batch-size", "4", "--block-size", "8", "--n-embd", "16", "--n-head", "2", "--n-layer", "1",
        "--pos-emb", "rope", "--no-full-eval",
    ]
    runs = {}
    for name, extra in (("matrices", ["--weight-decay", "0.5"]), ("all", ["--weight-decay", "0.5", "--decay-all"])):
        out = tmp_path / name
        result = subprocess.run([*base, "--out", str(out), *extra], capture_output=True, text=True,
                                cwd=tmp_path, timeout=120)
        assert result.returncode == 0, result.stderr
        runs[name] = (result.stdout, torch.load(out / "final.pt", map_location="cpu", weights_only=False))

    stdout, ckpt = runs["all"]
    assert ckpt["weight_decay"] == 0.5 and ckpt["decay_all"] is True
    n_params = sum(v.numel() for v in ckpt["model"].values())
    assert f"weight decay: 0.5 on all {n_params:,} parameters, biases and LayerNorm included" in stdout
    assert runs["matrices"][1]["decay_all"] is False
    # Same seed and batches, so decaying the LayerNorm gains as well is the only reason they differ.
    assert not torch.equal(runs["all"][1]["model"]["ln_f.weight"], runs["matrices"][1]["model"]["ln_f.weight"])

    # Without an amount it refuses, since the default already decays everything by 0.01.
    result = subprocess.run([*base, "--out", str(tmp_path / "bad"), "--decay-all"], capture_output=True,
                            text=True, cwd=tmp_path, timeout=120)
    assert result.returncode != 0 and "--decay-all needs --weight-decay" in result.stderr
