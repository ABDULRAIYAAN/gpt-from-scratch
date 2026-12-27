"""Tests for the bigram baseline: the counted table, full-split scoring and the CLI."""

import math
import os
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

import bigram
from bigram import BigramLanguageModel, count_table, score, table_from_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "input.txt")


def test_import_does_no_work():
    # Loading the text and training used to happen at import time; now only main() does.
    for name in ("text", "tok", "train_data", "val_data", "device"):
        assert not hasattr(bigram, name)


def test_count_table_is_the_normalised_counts():
    ids = torch.tensor([0, 1, 0, 1, 0, 2, 2])
    lp = count_table(ids, vocab_size=3, alpha=0.0)
    assert lp.shape == (3, 3)
    p = lp.exp()
    # After 0: 1 twice, 2 once. After 1: 0 twice. After 2: 2 once.
    assert torch.allclose(p[0], torch.tensor([0.0, 2 / 3, 1 / 3], dtype=torch.float64))
    assert torch.allclose(p[1], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(p[2], torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))


def test_count_table_smoothing():
    ids = torch.tensor([0, 1, 0, 1])
    p = count_table(ids, vocab_size=3, alpha=1.0).exp()
    assert torch.allclose(p.sum(dim=1), torch.ones(3, dtype=torch.float64))
    # Row 0 saw "0 -> 1" twice: (2 + 1) / (2 + 3); the unseen pairs get 1 / 5 each.
    assert p[0, 1].item() == pytest.approx(3 / 5)
    assert p[0, 0].item() == pytest.approx(1 / 5)
    # Row 2 never occurs as the current token, so smoothing makes it uniform.
    assert torch.allclose(p[2], torch.full((3,), 1 / 3, dtype=torch.float64))
    assert (p > 0).all()


def test_count_table_and_score_reject_bad_input():
    with pytest.raises(ValueError, match="at least 2 tokens"):
        count_table(torch.tensor([3]), vocab_size=5)
    with pytest.raises(ValueError, match="at least 2 tokens"):
        count_table(torch.zeros(2, 3, dtype=torch.long), vocab_size=5)
    with pytest.raises(ValueError, match="alpha must be non-negative"):
        count_table(torch.tensor([0, 1]), vocab_size=2, alpha=-0.5)
    with pytest.raises(ValueError, match="vocab_size must be positive"):
        count_table(torch.tensor([0, 1, 2]), vocab_size=0)
    with pytest.raises(ValueError, match="vocab_size must be positive"):
        BigramLanguageModel(vocab_size=0)
    with pytest.raises(ValueError, match="at least 2 tokens"):
        score(torch.zeros(4, 4), torch.tensor([1]))
    with pytest.raises(ValueError, match="log_probs must be square"):
        score(torch.zeros(3, 4), torch.tensor([0, 1]))


def test_model_generate_rejects_negative_tokens():
    model = BigramLanguageModel(5)
    with pytest.raises(ValueError, match="max_new_tokens must be non-negative"):
        model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=-1)


def test_score_matches_a_loop_and_skips_the_first_token():
    torch.manual_seed(0)
    V = 7
    lp = F.log_softmax(torch.randn(V, V, dtype=torch.float64), dim=-1)
    ids = torch.randint(V, (50,))
    r = score(lp, ids)
    expected = -sum(lp[ids[t - 1], ids[t]].item() for t in range(1, len(ids)))
    assert r["tokens"] == 49
    assert r["loss"] == pytest.approx(expected / 49)
    assert r["bits_per_char"] == pytest.approx(expected / 49 / math.log(2))


def test_uniform_table_scores_log2_vocab():
    V = 65
    lp = torch.full((V, V), -math.log(V), dtype=torch.float64)
    ids = torch.randint(V, (200,), generator=torch.Generator().manual_seed(1))
    assert score(lp, ids)["bits_per_char"] == pytest.approx(math.log2(V))


def test_counted_table_beats_any_other_table_on_its_own_text():
    # Plain counts are the maximum-likelihood bigram, so no other table scores better on the
    # text they were counted from: not random tables, and not a trained model either.
    g = torch.Generator().manual_seed(2)
    V = 6
    ids = torch.randint(V, (400,), generator=g)
    best = score(count_table(ids, V, alpha=0.0), ids)["loss"]
    for _ in range(20):
        other = F.log_softmax(torch.randn(V, V, generator=g, dtype=torch.float64), dim=-1)
        assert score(other, ids)["loss"] > best
    assert score(count_table(ids, V, alpha=1.0), ids)["loss"] > best


def test_trained_model_converges_to_the_counted_table():
    torch.manual_seed(3)
    V = 5
    ids = torch.randint(V, (2000,))
    model = BigramLanguageModel(V)
    opt = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.0)
    x, y = ids[:-1].unsqueeze(0), ids[1:].unsqueeze(0)  # (1, N-1): every pair in one batch
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    trained = table_from_model(model)
    assert trained.shape == (V, V) and trained.dtype == torch.float64
    assert torch.allclose(trained.exp().sum(dim=1), torch.ones(V, dtype=torch.float64))
    floor = score(count_table(ids, V, alpha=0.0), ids)[
        "loss"
    ]
    assert score(trained, ids)["loss"] == pytest.approx(floor, abs=1e-4)
    # The model's own loss on the same pairs is the same number score() gives.
    assert loss.item() == pytest.approx(score(trained, ids)["loss"], abs=1e-3)


def test_parse_args():
    if not os.path.exists(DATA):
        pytest.skip("Tiny Shakespeare not downloaded")
    args = bigram.parse_args([])
    assert args.alpha == 1.0 and not args.counts_only and args.device == "auto"
    args = bigram.parse_args(["--alpha", "0", "--counts-only"])
    assert args.alpha == 0.0 and args.counts_only
    with pytest.raises(SystemExit):
        bigram.parse_args(["--alpha", "-1"])
    with pytest.raises(SystemExit):
        bigram.parse_args(["--data", "nonexistent_file_abc123.txt"])


def test_counts_only_on_a_small_text(tmp_path, capsys):
    path = tmp_path / "tiny.txt"
    path.write_text("abcab" * 40 + "cba" * 20, encoding="utf-8")
    bigram.main(["--data", str(path), "--counts-only", "--device", "cpu"])
    out = capsys.readouterr().out
    assert "step" not in out and "--- sample ---" not in out
    assert "| counted, alpha 1 |" in out
    assert f"| uniform over 3 characters | | {math.log(3):.4f} | {math.log2(3):.3f} |" in out


def test_full_split_numbers_for_tiny_shakespeare():
    if not os.path.exists(DATA):
        pytest.skip("Tiny Shakespeare not downloaded")
    result = subprocess.run([sys.executable, "bigram.py", "--counts-only", "--device", "cpu"],
                            cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "full validation split: 111,540 characters" in result.stdout
    # The README's number for the counted baseline, and the floor on the training text.
    assert "| counted, alpha 1 | 2.4546 | 2.4819 | **3.581** |" in result.stdout
    assert "| uniform over 65 characters | | 4.1744 | 6.022 |" in result.stdout
    # Plain counts leave 23 validation pairs (187 targets) that never occur in training at
    # probability 0, so the validation loss is infinite; smoothing is what makes it finite.
    zero = subprocess.run([sys.executable, "bigram.py", "--counts-only", "--alpha", "0", "--device", "cpu"],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert "| counted, alpha 0 | 2.4519 | inf | **inf** |" in zero.stdout
