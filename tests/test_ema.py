"""train.py --ema: exponential moving averages of the weights, saved as ema-DECAY.pt."""

import copy

import pytest
import torch

from data import split_text
from evaluate import evaluate_text, load_checkpoint
from model import GPT, GPTConfig
from train import (RESUME_FILE, check_ema_decays, ema_beta, ema_filename, ema_validation_line,
                   settings_mismatch, update_ema)
from test_resume import TINY, load, same_weights, tiny_text, train


def tiny_model(**kw):
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=11, block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.0, **kw))


def test_ema_beta_starts_at_zero_and_rises_towards_the_decay():
    assert ema_beta(0.999, 1) == 0.0  # the first step's weights are the whole average
    betas = [ema_beta(0.99, n) for n in range(1, 2000)]
    assert all(b2 > b1 for b1, b2 in zip(betas, betas[1:]))
    assert betas[-1] == pytest.approx(0.99, abs=1e-8)
    with pytest.raises(ValueError):
        ema_beta(0.9, 0)


@pytest.mark.parametrize("decay", [0.5, 0.9, 0.999])
def test_the_running_update_is_the_bias_corrected_weighted_average(decay):
    # avg_n = sum_k (1 - d) d^(n-k) w_k / (1 - d^n), computed directly and by the running update.
    torch.manual_seed(1)
    ws = [torch.randn(5, dtype=torch.float64) for _ in range(30)]
    avg = torch.zeros(5, dtype=torch.float64)
    for n, w in enumerate(ws, start=1):
        avg = ema_beta(decay, n) * avg + (1 - ema_beta(decay, n)) * w
        direct = sum((1 - decay) * decay ** (n - k) * ws[k - 1] for k in range(1, n + 1)) / (1 - decay ** n)
        assert torch.allclose(avg, direct, atol=1e-12)


def test_update_ema_averages_every_parameter_in_place():
    model = tiny_model()
    ema = copy.deepcopy(model)
    update_ema(ema, model, 0.9, 1)  # step 1: becomes a copy, whatever it held before
    assert same_weights(ema.state_dict(), model.state_dict())
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    update_ema(ema, model, 0.9, 2)
    w = 1 - ema_beta(0.9, 2)  # 1 - 0.9 * 0.1 / 0.19
    for k, v in ema.state_dict().items():
        assert torch.allclose(v, before[k] + w, atol=1e-6), k


def test_update_ema_keeps_a_tied_matrix_tied():
    model = tiny_model(tie_weights=True)
    ema = copy.deepcopy(model)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(2.0)
    update_ema(ema, model, 0.5, 2)
    assert ema.lm_head.weight is ema.token_embedding_table.weight
    # Averaged once: 2/3 of the way from w to 2w, not applied twice through the two names.
    w = model.lm_head.weight / 2
    assert torch.allclose(ema.lm_head.weight, w + (1 - ema_beta(0.5, 2)) * w, atol=1e-6)


def test_check_ema_decays():
    assert check_ema_decays(None) == []
    assert check_ema_decays([0.99, 0.999]) == [0.99, 0.999]
    for bad in ([0.0], [1.0], [1.5], [-0.1], [0.9, 0.9]):
        with pytest.raises(ValueError):
            check_ema_decays(bad)
    assert ema_filename(0.999) == "ema-0.999.pt" and ema_filename(0.99) == "ema-0.99.pt"


def test_ema_validation_line():
    line = ema_validation_line({"decay": 0.999, "bits_per_char": 2.2101, "loss": 1.5321, "vs_final": -0.0012})
    assert line == "EMA 0.999 (ema-0.999.pt): 2.210 bits/char (loss 1.5321) | EMA - last step -0.0012"


def test_ema_doesnt_change_the_run_and_saves_a_scored_average(tmp_path):
    data = tiny_text(tmp_path)
    base = [*TINY, "--data", str(data), "--lr-schedule", "cosine", "--warmup-iters", "2"]
    plain = train([*base, "--out", str(tmp_path / "plain")], tmp_path)
    avg = train([*base, "--out", str(tmp_path / "avg"), "--ema", "0.5", "0.9"], tmp_path)
    assert plain.returncode == 0, plain.stderr
    assert avg.returncode == 0, avg.stderr
    assert "weight averages (EMA): decay 0.5 (about the last 2 steps) -> ema-0.5.pt" in avg.stdout

    # No random numbers drawn: the same weights, estimates, full-split scores and sample.
    for name in ("ckpt.pt", "final.pt"):
        a, b = load(tmp_path / "plain" / name), load(tmp_path / "avg" / name)
        assert same_weights(a["model"], b["model"])
        assert (a["step"], a["val_loss"], a["history"], a["val_full"]) == (b["step"], b["val_loss"], b["history"], b["val_full"])
        assert b["ema_decay"] is None
    assert (tmp_path / "plain" / "sample.txt").read_text(encoding="utf-8") == \
        (tmp_path / "avg" / "sample.txt").read_text(encoding="utf-8")

    final = load(tmp_path / "avg" / "final.pt")
    for decay in (0.5, 0.9):
        ema = load(tmp_path / "avg" / ema_filename(decay))
        assert ema["ema_decay"] == decay and ema["step"] == 12
        assert ema["model_config"] == final["model_config"] and ema["tokenizer"] == final["tokenizer"]
        assert not same_weights(ema["model"], final["model"])
        assert isinstance(ema["val_loss"], float)
        line = next(l for l in avg.stdout.splitlines() if l.startswith(f"EMA {decay:g} ("))
        assert f"{ema['val_full']['bits_per_char']:.3f} bits/char" in line
        # The saved score is evaluate.py's number for the file, and the file loads like any checkpoint.
        model, tok = load_checkpoint(str(tmp_path / "avg" / ema_filename(decay)), "cpu")
        r = evaluate_text(model, tok, split_text(data.read_text(encoding="utf-8"))[1])
        assert r["chars"] == ema["val_full"]["chars"]
        assert r["loss"] == pytest.approx(ema["val_full"]["loss"], rel=1e-6)
    # The average with the shorter memory sits closer to the last step's weights.
    dist = {d: sum((load(tmp_path / "avg" / ema_filename(d))["model"][k] - final["model"][k]).norm() ** 2
                   for k in final["model"]) for d in (0.5, 0.9)}
    assert dist[0.5] < dist[0.9]


def test_after_one_step_the_average_is_that_step(tmp_path):
    data = tiny_text(tmp_path)
    one = [a if a != "12" else "1" for a in TINY]  # --max-iters 1
    result = train([*one, "--data", str(data), "--out", str(tmp_path / "run"), "--ema", "0.999"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert same_weights(load(tmp_path / "run" / "ema-0.999.pt")["model"], load(tmp_path / "run" / "final.pt")["model"])


def test_a_resumed_run_ends_with_the_same_averages(tmp_path):
    data = tiny_text(tmp_path)
    base = [*TINY, "--data", str(data), "--ema", "0.8"]
    whole = train([*base, "--out", str(tmp_path / "whole")], tmp_path)
    assert whole.returncode == 0, whole.stderr
    cut = tmp_path / "cut"
    assert train([*base, "--out", str(cut), "--stop-at", "5"], tmp_path).returncode == 0
    assert set(load(cut / RESUME_FILE)["ema"]) == {"0.8"}
    # The average has to come back from resume.pt, not restart from the weights at step 6.
    second = train([*base, "--out", str(cut), "--resume"], tmp_path)
    assert second.returncode == 0, second.stderr
    for name in ("final.pt", "ema-0.8.pt"):
        a, b = load(tmp_path / "whole" / name), load(cut / name)
        assert same_weights(a["model"], b["model"]), name
        assert a["val_loss"] == b["val_loss"] and a["val_full"] == b["val_full"]


def test_resume_refuses_different_averages(tmp_path):
    data = tiny_text(tmp_path)
    out = tmp_path / "run"
    assert train([*TINY, "--data", str(data), "--out", str(out), "--stop-at", "3"], tmp_path).returncode == 0
    result = train([*TINY, "--data", str(data), "--out", str(out), "--resume", "--ema", "0.9"], tmp_path)
    assert result.returncode != 0 and "  ema: None in resume.pt, [0.9] now" in result.stderr
    # Resume files from before --ema have no "ema" setting and count as without it.
    assert settings_mismatch({"seed": 1}, {"seed": 1, "ema": None}) == []


@pytest.mark.parametrize("bad", [["1.0"], ["0"], ["0.9", "0.9"]])
def test_bad_decays_are_refused_before_training(tmp_path, bad):
    data = tiny_text(tmp_path)
    result = train([*TINY, "--data", str(data), "--out", str(tmp_path / "run"), "--ema", *bad], tmp_path)
    assert result.returncode != 0 and "--ema:" in result.stderr
    assert not (tmp_path / "run" / "final.pt").exists()
