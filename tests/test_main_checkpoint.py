"""The committed rotary-position checkpoint (checkpoints/rope.pt) is the model sample.py,
app.py and the main demo page use; the learned-position one (checkpoints/ckpt.pt) stays as
the baseline the results compare against."""

import os
import subprocess
import sys

import pytest
import torch

import app
import export_web
from data import DEFAULT_PATH, split_text
from evaluate import evaluate_text, load_checkpoint
from model import GPT, GPTConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.join(ROOT, "checkpoints", "rope.pt")
LEARNED = os.path.join(ROOT, "checkpoints", "ckpt.pt")

needs_data = pytest.mark.skipif(not os.path.exists(DEFAULT_PATH), reason="dataset not downloaded")


def test_main_checkpoint_is_the_rotary_model():
    ckpt = torch.load(MAIN, map_location="cpu", weights_only=False)
    config = GPTConfig(**ckpt["model_config"])
    assert config.pos_emb == "rope" and config.block_size == 64 and config.vocab_size == 65
    model = GPT(config)
    model.load_state_dict(ckpt["model"])  # strict: every key present, nothing extra
    assert model.num_params() == 808_513
    assert not any("position" in k for k in ckpt["model"])
    assert len(ckpt["chars"]) == 65
    # trained for the same 5,000 steps as the learned model, and the step kept is the last one
    assert ckpt["step"] == ckpt["max_iters"] == 5000
    # with warmup + cosine decay (100 warmup steps, down to a tenth of the 1e-3 peak), no clipping
    assert ckpt["seed"] == 1337 and ckpt["lr_schedule"] == "cosine"
    assert ckpt["warmup_iters"] == 100 and ckpt["learning_rate"] == 1e-3 and ckpt["grad_clip"] == 0.0
    assert "optimizer" not in ckpt  # a plain checkpoint, not a resume file


def test_everything_defaults_to_it():
    assert app.DEFAULT_CKPT == MAIN
    assert export_web.DEFAULT_CKPT == MAIN
    assert export_web.LEARNED_CKPT == LEARNED
    out = subprocess.run([sys.executable, "sample.py", "--tokens", "20", "--seed", "0", "--device", "cpu"],
                         capture_output=True, text=True, check=True, cwd=ROOT).stdout
    ckpt = torch.load(MAIN, map_location="cpu", weights_only=False)
    assert out.startswith(f"loaded checkpoint from step {ckpt['step']} (val loss {ckpt['val_loss']:.4f})")


@needs_data
def test_saved_full_split_score_is_exact():
    """train.py saved the full-split score in the checkpoint; evaluate.py gives the same number."""
    model, tok = load_checkpoint(MAIN, "cpu")
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        _, val_text = split_text(f.read())
    r = evaluate_text(model, tok, val_text)
    saved = torch.load(MAIN, map_location="cpu", weights_only=False)["val_full"]
    assert r["loss"] == pytest.approx(saved["loss"], abs=1e-4)
    assert r["bits_per_char"] == pytest.approx(saved["bits_per_char"], abs=1e-4)


@needs_data
def test_it_beats_the_learned_model():
    """The reason for the swap: on the full validation split the rotary model needs clearly
    fewer bits per character than the learned-position one (2.237 against 2.327)."""
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        _, val_text = split_text(f.read())
    bits = {}
    for path in (MAIN, LEARNED):
        model, tok = load_checkpoint(path, "cpu")
        bits[path] = evaluate_text(model, tok, val_text)["bits_per_char"]
    assert bits[LEARNED] - bits[MAIN] > 0.07
