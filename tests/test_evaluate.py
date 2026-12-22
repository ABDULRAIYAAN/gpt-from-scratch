import math
import os
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from data import DEFAULT_PATH, split_text
from bigram import count_table, score
from evaluate import (CHAR_CLASSES, bigram_by_char_class, char_classes, check_window, class_context_rows, class_rows,
                      context_buckets, evaluate_text, load_checkpoint, loss_by_char_class, loss_by_char_context,
                      loss_by_class_and_context, loss_by_context, nll_by_context, per_target_nll, token_char_counts,
                      total_nll)
from model import GPT, GPTConfig
from tokenizer import BPETokenizer, CharTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "checkpoints", "ckpt.pt")
ROPE = os.path.join(ROOT, "checkpoints", "rope.pt")

TINY = GPTConfig(vocab_size=11, block_size=8, n_embd=16, n_head=2, n_layer=2, dropout=0.0)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return GPT(TINY).eval()


def random_ids(n, seed=0):
    return torch.randint(TINY.vocab_size, (n,), generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def nll_one_at_a_time(model, ids):
    """Reference: predict each token from up to block_size tokens before it, one forward pass each."""
    T, total = model.config.block_size, 0.0
    for t in range(1, len(ids)):
        context = ids[max(0, t - T) : t].unsqueeze(0)
        logits, _ = model(context)
        total -= F.log_softmax(logits[0, -1], dim=-1)[ids[t]].item()
    return total


@torch.no_grad()
def nll_back_to_back(model, ids):
    """Reference for the default stride: consecutive non-overlapping windows, every position scored."""
    T, total = model.config.block_size, 0.0
    for begin in range(0, len(ids) - 1, T):
        x = ids[begin : begin + T][: len(ids) - 1 - begin]
        y = ids[begin + 1 : begin + 1 + len(x)]
        logits, _ = model(x.unsqueeze(0))
        total += F.cross_entropy(logits[0], y, reduction="sum").item()
    return total


@pytest.mark.parametrize("n", [2, 5, 8, 9, 30, 41])
@pytest.mark.parametrize("stride", [1, 3, 8])
def test_every_token_is_scored_once(n, stride):
    nll, count = total_nll(tiny_model(), random_ids(n), stride=stride, batch_size=4)
    assert count == n - 1 and nll > 0


@pytest.mark.parametrize("n", [5, 8, 30, 41])
def test_default_stride_matches_back_to_back_windows(n):
    model, ids = tiny_model(), random_ids(n, seed=n)
    nll, _ = total_nll(model, ids, batch_size=3)
    assert nll == pytest.approx(nll_back_to_back(model, ids), rel=1e-5)


@pytest.mark.parametrize("n", [5, 8, 30, 41])
def test_stride_one_gives_every_token_its_full_context(n):
    model, ids = tiny_model(), random_ids(n, seed=n)
    nll, _ = total_nll(model, ids, stride=1, batch_size=5)
    assert nll == pytest.approx(nll_one_at_a_time(model, ids), rel=1e-5)


def test_stride_must_fit_in_the_context_window():
    model, ids = tiny_model(), random_ids(50)
    with pytest.raises(ValueError):
        total_nll(model, ids, stride=0)
    with pytest.raises(ValueError):
        total_nll(model, ids, stride=TINY.block_size + 1)


def test_uniform_model_scores_log2_vocab_bits_per_char():
    # A model whose output layer is all zeros gives every character probability 1/65.
    text = "First Citizen:\nBefore we proceed any further, hear me speak.\n"
    tok = CharTokenizer(sorted(set(text)) + [chr(0x100 + i) for i in range(65 - len(set(text)))])
    model = GPT(GPTConfig(vocab_size=65, block_size=16, n_embd=16, n_head=2, n_layer=1, dropout=0.0))
    torch.nn.init.zeros_(model.lm_head.weight)
    torch.nn.init.zeros_(model.lm_head.bias)
    r = evaluate_text(model, tok, text)
    assert r["tokens"] == r["chars"] == len(text) - 1
    assert r["bits_per_char"] == pytest.approx(math.log2(65), rel=1e-6)
    assert r["bits_per_token"] == pytest.approx(r["bits_per_char"])


def test_bits_per_char_divides_by_characters_not_tokens():
    text = "the cat and the hat, then the other thing. " * 20
    tok = BPETokenizer.train(text, 300)
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=16, n_embd=16, n_head=2, n_layer=1, dropout=0.0))
    r = evaluate_text(model, tok, text)
    ids = tok.encode(text)
    assert r["tokens"] == len(ids) - 1
    assert r["chars"] == len(text) - len(tok.decode(ids[:1]))
    assert r["chars_per_token"] > 1.5  # the merges do compress this text
    assert r["bits_per_char"] == pytest.approx(r["bits_per_token"] * r["tokens"] / r["chars"])


def test_evaluation_leaves_the_model_mode_alone():
    model = tiny_model().train()
    total_nll(model, random_ids(20))
    assert model.training


def test_split_text_matches_the_old_token_split_for_characters():
    # train.py used to split the encoded tokens; for characters, splitting the text is identical.
    text = "".join(chr(97 + (i * 7) % 26) for i in range(1001))
    tok = CharTokenizer.from_text(text)
    data = tok.encode(text)
    n = int(0.9 * len(data))
    train_text, val_text = split_text(text)
    assert tok.encode(train_text) == data[:n] and tok.encode(val_text) == data[n:]
    assert train_text + val_text == text


@pytest.mark.skipif(not (os.path.exists(CKPT) and os.path.exists(DEFAULT_PATH)),
                    reason="trained checkpoint or dataset not present")
def test_committed_checkpoint_on_the_full_validation_split():
    model, tok = load_checkpoint(CKPT, "cpu")
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        _, val_text = split_text(f.read())
    r = evaluate_text(model, tok, val_text)
    # For characters, bits per character is just the loss in bits.
    assert r["bits_per_char"] == pytest.approx(r["loss"] / math.log(2))
    # Close to the val loss saved at training time, which was estimated from random batches.
    assert r["loss"] == pytest.approx(torch.load(CKPT, map_location="cpu")["val_loss"], abs=0.05)


# --- loss by context length -------------------------------------------------------------


@torch.no_grad()
def nll_per_context_reference(model, ids, context_of):
    """Score target t from exactly context_of(t) tokens before it, one forward pass each,
    and add the nats up by context length."""
    T = model.config.block_size
    nll, count = torch.zeros(T, dtype=torch.float64), torch.zeros(T, dtype=torch.long)
    for t in range(1, len(ids)):
        c = context_of(t)
        logits, _ = model(ids[t - c : t].unsqueeze(0))
        nll[c - 1] -= F.log_softmax(logits[0, -1], dim=-1)[ids[t]].item()
        count[c - 1] += 1
    return nll, count


@pytest.mark.parametrize("n", [2, 5, 9, 30, 41])
@pytest.mark.parametrize("stride", [1, 3, 8])
def test_loss_by_context_adds_up_to_the_total(n, stride):
    model, ids = tiny_model(), random_ids(n, seed=n)
    nll, count = nll_by_context(model, ids, stride=stride, batch_size=4)
    total, scored = total_nll(model, ids, stride=stride, batch_size=4)
    assert nll.shape == count.shape == (TINY.block_size,)
    assert count.sum().item() == scored == n - 1
    assert nll.sum().item() == pytest.approx(total, rel=1e-6)


@pytest.mark.parametrize("n", [5, 8, 30, 41])
def test_back_to_back_windows_give_each_position_its_own_context(n):
    # With stride = block_size, target t sits at position (t-1) % T of its window.
    model, ids = tiny_model(), random_ids(n, seed=n)
    T = TINY.block_size
    nll, count = nll_by_context(model, ids, batch_size=3)
    ref_nll, ref_count = nll_per_context_reference(model, ids, lambda t: (t - 1) % T + 1)
    assert torch.equal(count, ref_count)
    assert torch.allclose(nll, ref_nll, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("n", [5, 30])
def test_stride_one_gives_each_target_all_the_context_it_can(n):
    model, ids = tiny_model(), random_ids(n, seed=n)
    T = TINY.block_size
    nll, count = nll_by_context(model, ids, stride=1, batch_size=5)
    ref_nll, ref_count = nll_per_context_reference(model, ids, lambda t: min(t, T))
    assert torch.equal(count, ref_count)
    assert torch.allclose(nll, ref_nll, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("T", [1, 2, 5, 8, 64, 100, 256])
def test_context_buckets_cover_every_length_once(T):
    buckets = context_buckets(T)
    lengths = [c for lo, hi in buckets for c in range(lo, hi + 1)]
    assert lengths == list(range(1, T + 1))
    assert [hi for _, hi in buckets] == [min(2 ** k, T) for k in range(len(buckets))]  # 1, 2, 4, 8, ... T


def test_loss_by_context_rows_average_to_evaluate_text():
    text = "".join(chr(97 + (i * 7 + i // 5) % 11) for i in range(300))
    tok = CharTokenizer.from_text(text)
    model = tiny_model()
    for stride in (None, 3):
        rows = loss_by_context(model, tok, text, stride=stride)
        r = evaluate_text(model, tok, text, stride=stride)
        assert sum(row["targets"] for row in rows) == r["tokens"]
        assert sum(row["share"] for row in rows) == pytest.approx(1.0)
        assert all(row["targets"] > 0 for row in rows)  # empty buckets are left out
        avg = sum(row["loss"] * row["targets"] for row in rows) / r["tokens"]
        assert avg == pytest.approx(r["loss"], rel=1e-6)
        assert all(row["bits_per_token"] == pytest.approx(row["loss"] / math.log(2)) for row in rows)


def test_loss_by_context_leaves_the_model_mode_alone():
    model = tiny_model().train()
    nll_by_context(model, random_ids(20))
    assert model.training


@pytest.mark.skipif(not (os.path.exists(CKPT) and os.path.exists(DEFAULT_PATH)),
                    reason="trained checkpoint or dataset not present")
def test_committed_checkpoint_does_better_with_more_context():
    model, tok = load_checkpoint(CKPT, "cpu")
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        _, val_text = split_text(f.read())
    rows = loss_by_context(model, tok, val_text)
    bits = [row["bits_per_token"] for row in rows]
    assert [row["context"] for row in rows] == context_buckets(64)
    # One character of context is worth far less than 33-64; the first few buckets fall steadily.
    assert bits[0] > bits[1] > bits[2] > bits[3] > bits[-1]
    assert bits[0] - bits[-1] > 1.0

    # The command line prints the same table.
    out = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py"), CKPT, "--by-context",
                          "--device", "cpu"], capture_output=True, text=True, check=True, cwd=ROOT).stdout
    assert "by context length (chars the prediction could see)" in out
    assert f"| 33-64 | {rows[-1]['targets']:,} |" in out
    assert f"{rows[0]['bits_per_token']:.3f}" in out


# ---- per-target scores and context counted in characters ----

@pytest.mark.parametrize("n", [2, 5, 9, 30, 41])
@pytest.mark.parametrize("stride", [1, 3, 8])
def test_per_target_nll_adds_up_to_the_total(n, stride):
    model, ids = tiny_model(), random_ids(n, seed=n)
    nll, context = per_target_nll(model, ids, stride=stride, batch_size=4)
    total, scored = total_nll(model, ids, stride=stride, batch_size=4)
    assert nll.shape == context.shape == (n - 1,)
    assert nll.sum().item() == pytest.approx(total, rel=1e-6)
    assert 1 <= context.min() and context.max() <= TINY.block_size


@pytest.mark.parametrize("stride,context_of", [(None, lambda t: (t - 1) % TINY.block_size + 1),
                                               (1, lambda t: min(t, TINY.block_size))])
def test_per_target_nll_matches_scoring_each_target_on_its_own(stride, context_of):
    model, ids = tiny_model(), random_ids(30, seed=3)
    nll, context = per_target_nll(model, ids, stride=stride, batch_size=3)
    with torch.no_grad():
        for t in range(1, len(ids)):
            c = context_of(t)
            assert context[t - 1].item() == c
            logits, _ = model(ids[t - c : t].unsqueeze(0))
            ref = -F.log_softmax(logits[0, -1], dim=-1)[ids[t]].item()
            assert nll[t - 1].item() == pytest.approx(ref, rel=1e-5, abs=1e-6)


def test_nll_by_context_is_unchanged_by_building_on_per_target_nll():
    # The slots are just the per-target scores added up by context length.
    model, ids = tiny_model(), random_ids(41, seed=5)
    nll, count = nll_by_context(model, ids, stride=3)
    per, context = per_target_nll(model, ids, stride=3)
    for c in range(1, TINY.block_size + 1):
        assert count[c - 1].item() == (context == c).sum().item()
        assert nll[c - 1].item() == pytest.approx(per[context == c].sum().item(), abs=1e-9)


ODD_TEXT = "Café naïve — 東京 👋🏽 done.\nO Romeo, Romeo! wherefore art thou Romeo?\t ünïcödé " * 3


def test_token_char_counts_add_up_to_the_text():
    bpe = BPETokenizer.train(ODD_TEXT, 300)
    ids = bpe.encode(ODD_TEXT)
    counts = token_char_counts(bpe, ids)
    assert counts.shape == (len(ids),)
    assert counts.sum().item() == len(ODD_TEXT)
    # Each prefix of tokens is credited with the characters that have started by its end.
    for k in range(1, len(ids) + 1):
        raw = b"".join(bpe.vocab[i] for i in ids[:k])
        assert counts[:k].sum().item() == sum(1 for byte in raw if byte & 0xC0 != 0x80)
    char = CharTokenizer.from_text(ODD_TEXT)
    assert torch.equal(token_char_counts(char, char.encode(ODD_TEXT)), torch.ones(len(ODD_TEXT), dtype=torch.long))


def test_char_context_is_token_context_for_the_character_tokenizer():
    # With one character per token, counting context in characters changes nothing.
    text = "".join(chr(97 + (i * 7 + i // 5) % 11) for i in range(300))
    tok, model = CharTokenizer.from_text(text), tiny_model()
    for stride in (None, 3):
        by_tok = loss_by_context(model, tok, text, stride=stride)
        by_char = loss_by_char_context(model, tok, text, stride=stride)
        assert [r["context"] for r in by_char] == [r["context"] for r in by_tok]
        assert [r["targets"] for r in by_char] == [r["targets"] for r in by_tok]
        for a, b in zip(by_char, by_tok):
            assert a["chars"] == a["targets"]
            assert a["bits_per_char"] == pytest.approx(b["bits_per_token"], rel=1e-9)


def tiny_bpe(text, seed=0):
    tok = BPETokenizer.train(text, 280)
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=2, dropout=0.0)
    return GPT(cfg).eval(), tok


SPEECH = ("To be, or not to be, that is the question: whether 'tis nobler in the mind to suffer "
          "the slings and arrows of outrageous fortune, or to take arms against a sea of troubles. ") * 4


@pytest.mark.parametrize("stride", [None, 1, 5])
def test_bpe_char_context_counts_the_characters_the_model_saw(stride):
    model, tok = tiny_bpe(SPEECH)
    rows = loss_by_char_context(model, tok, SPEECH, stride=stride)
    ids = tok.encode(SPEECH)
    nll, context = per_target_nll(model, torch.tensor(ids), stride=stride)

    # Reference: decode each target's context and target and bucket them by hand.
    ref = {}
    for t in range(1, len(ids)):
        c = context[t - 1].item()
        n_ctx = len(tok.decode(ids[t - c : t]))  # the speech is ASCII, so bytes are characters
        bucket = next(b for b in context_buckets(1024) if b[0] <= n_ctx <= b[1])
        r = ref.setdefault(bucket, [0, 0.0, 0])
        r[0] += 1
        r[1] += nll[t - 1].item()
        r[2] += len(tok.decode([ids[t]]))
    assert [row["context"] for row in rows] == sorted(ref)
    for row in rows:
        n, nats, chars = ref[row["context"]]
        assert row["targets"] == n and row["chars"] == chars
        assert row["bits_per_char"] == pytest.approx(nats / chars / math.log(2), rel=1e-9)
    # BPE tokens are several characters long, so a window of 8 tokens reaches well past 8 characters.
    assert rows[-1]["context"][1] > 8

    # Added back up, the rows give exactly evaluate_text's bits per character.
    r = evaluate_text(model, tok, SPEECH, stride=stride)
    assert sum(row["targets"] for row in rows) == r["tokens"]
    assert sum(row["chars"] for row in rows) == r["chars"]
    bits = sum(row["bits_per_char"] * row["chars"] for row in rows) / r["chars"]
    assert bits == pytest.approx(r["bits_per_char"], rel=1e-6)  # total_nll adds float32 sums
    assert all(row["context"][1] & (row["context"][1] - 1) == 0 for row in rows)  # power-of-two buckets


def test_by_context_chars_prints_both_models_side_by_side(tmp_path):
    text = SPEECH * 3
    data = tmp_path / "speech.txt"
    data.write_text(text, encoding="utf-8")
    _, val_text = split_text(text)
    bpe_model, bpe_tok = tiny_bpe(text)
    char_tok = CharTokenizer.from_text(text)
    torch.manual_seed(1)
    char_model = GPT(GPTConfig(vocab_size=char_tok.vocab_size, block_size=8, n_embd=16, n_head=2,
                               n_layer=2, dropout=0.0)).eval()
    paths = []
    for name, model, tok in [("char.pt", char_model, char_tok), ("bpe.pt", bpe_model, bpe_tok)]:
        torch.save({"model": model.state_dict(), "model_config": vars(model.config), "tokenizer": tok.state()},
                   tmp_path / name)
        paths.append(str(tmp_path / name))

    out = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py"), *paths, "--data", str(data),
                          "--by-context", "chars", "--device", "cpu"],
                         capture_output=True, text=True, check=True, cwd=ROOT).stdout
    assert out.count("by context length (chars the prediction could see)") == 2
    assert "side by side" in out
    char_rows = loss_by_char_context(char_model, char_tok, val_text)
    bpe_rows = loss_by_char_context(bpe_model, bpe_tok, val_text)
    assert f"| 5-8 | {char_rows[3]['bits_per_char']:.3f} | " in out
    last = bpe_rows[-1]
    assert f"| {last['context'][0]}-{last['context'][1]} |  | {last['bits_per_char']:.3f} |" in out

    # Plain --by-context still counts tokens.
    out = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py"), paths[1], "--data", str(data),
                          "--by-context", "--device", "cpu"],
                         capture_output=True, text=True, check=True, cwd=ROOT).stdout
    assert "by context length (tokens the prediction could see)" in out and "side by side" not in out


# ---- a shorter window than block_size, to compare models trained with different windows ----


def test_window_defaults_to_block_size():
    model, ids = tiny_model(), random_ids(41, seed=4)
    T = TINY.block_size
    assert check_window(None, T) == T
    for stride in [None, 1, 3]:
        assert total_nll(model, ids, stride, 4) == total_nll(model, ids, stride, 4, window=T)
        a, b = per_target_nll(model, ids, stride, 4), per_target_nll(model, ids, stride, 4, window=T)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_window_must_fit_the_model_and_the_stride_must_fit_the_window():
    model, ids = tiny_model(), random_ids(30)
    for bad in [0, TINY.block_size + 1]:
        with pytest.raises(ValueError, match="window"):
            total_nll(model, ids, window=bad)
    with pytest.raises(ValueError, match="stride"):
        total_nll(model, ids, stride=5, window=4)


@pytest.mark.parametrize("window", [1, 3, 5])
@pytest.mark.parametrize("stride,context_of", [(None, lambda t, w: (t - 1) % w + 1), (1, lambda t, w: min(t, w))])
def test_window_caps_the_context_of_every_target(window, stride, context_of):
    model, ids = tiny_model(), random_ids(30, seed=window)
    nll, context = per_target_nll(model, ids, stride=stride, batch_size=3, window=window)
    total, scored = total_nll(model, ids, stride=stride, batch_size=3, window=window)
    assert scored == len(ids) - 1 and nll.sum().item() == pytest.approx(total, rel=1e-6)
    with torch.no_grad():
        for t in range(1, len(ids)):
            c = context_of(t, window)
            assert context[t - 1].item() == c
            logits, _ = model(ids[t - c : t].unsqueeze(0))
            ref = -F.log_softmax(logits[0, -1], dim=-1)[ids[t]].item()
            assert nll[t - 1].item() == pytest.approx(ref, rel=1e-5, abs=1e-6)


def test_a_window_scores_like_a_model_trained_with_that_block_size():
    # A model with block_size 8 read through a 4-token window is the same function as the
    # model with block_size 4 that keeps the first 4 rows of its position table.
    big = tiny_model(seed=2)
    small = GPT(GPTConfig(**{**vars(TINY), "block_size": 4})).eval()
    state = big.state_dict()
    state["position_embedding_table.weight"] = state["position_embedding_table.weight"][:4]
    small.load_state_dict(state)
    ids = random_ids(37, seed=9)
    for stride in [None, 1, 3]:
        a = total_nll(big, ids, stride, 4, window=4)[0]
        b = total_nll(small, ids, stride, 4)[0]
        assert a == pytest.approx(b, rel=1e-6)


def test_loss_by_context_stops_at_the_window():
    tok = CharTokenizer.from_text(SPEECH)
    torch.manual_seed(0)
    model = GPT(GPTConfig(**{**vars(TINY), "vocab_size": tok.vocab_size})).eval()
    nll, count = nll_by_context(model, torch.tensor(tok.encode(SPEECH)), window=4)
    assert nll.shape == count.shape == (4,)
    rows = loss_by_context(model, tok, SPEECH, window=4)
    assert rows[-1]["context"] == (3, 4) and sum(r["targets"] for r in rows) == len(SPEECH) - 1
    char_rows = loss_by_char_context(model, tok, SPEECH, window=4)
    assert [r["context"] for r in char_rows] == [r["context"] for r in rows]


def test_window_on_the_command_line(tmp_path):
    text = SPEECH * 3
    data = tmp_path / "speech.txt"
    data.write_text(text, encoding="utf-8")
    _, val_text = split_text(text)
    tok = CharTokenizer.from_text(text)
    torch.manual_seed(1)
    model = GPT(GPTConfig(**{**vars(TINY), "vocab_size": tok.vocab_size})).eval()
    path = tmp_path / "char.pt"
    torch.save({"model": model.state_dict(), "model_config": vars(model.config), "tokenizer": tok.state()}, path)
    cmd = [sys.executable, os.path.join(ROOT, "evaluate.py"), str(path), "--data", str(data), "--device", "cpu"]

    out = subprocess.run(cmd + ["--window", "4", "--stride", "1"], capture_output=True, text=True,
                         check=True, cwd=ROOT).stdout
    r = evaluate_text(model, tok, val_text, stride=1, window=4)
    assert f"| 4 | {r['loss']:.4f} | {r['bits_per_token']:.3f} | **{r['bits_per_char']:.3f}** |" in out

    # Too big for this checkpoint, or a stride longer than the window: a clear error, not a traceback.
    for extra in [["--window", "9"], ["--window", "4", "--stride", "5"]]:
        res = subprocess.run(cmd + extra, capture_output=True, text=True, cwd=ROOT)
        assert res.returncode == 2 and "Traceback" not in res.stderr and str(path) in res.stderr


# ---- bits per character by kind of character (--by-class) ----


def test_char_classes_sort_every_kind_of_character():
    text = "ROMEO:\nI'll go; 'tis well-a-day."
    expected = {
        "R": "word start, capital", "O": "inside a word, capital", ":": "punctuation", "\n": "newline",
        " ": "space", ";": "punctuation", "-": "punctuation", ".": "punctuation", "'": "punctuation",
    }
    classes = [CHAR_CLASSES[k] for k in char_classes(text).tolist()]
    assert len(classes) == len(text)
    for ch, name in zip(text, classes):
        if ch in expected:
            assert name == expected[ch], ch
    def at(word, i):  # the class of word[i] at the word's first occurrence in text
        return classes[text.index(word) + i]
    assert at("I'll", 0) == "word start, capital"
    assert at("I'll", 2) == at("I'll", 3) == "inside a word, lowercase"  # an apostrophe inside a word joins it
    assert at("'tis", 1) == "word start, lowercase"                       # ... but not one that starts a word
    assert at("go", 0) == "word start, lowercase" and at("go", 1) == "inside a word, lowercase"
    assert at("-a-", 1) == "word start, lowercase" and at("-day", 1) == "word start, lowercase"
    assert char_classes("").shape == (0,)


def test_class_rows_add_up_to_the_total():
    text = SPEECH
    nll = torch.rand(len(text) - 1, generator=torch.Generator().manual_seed(0), dtype=torch.float64) * 3
    rows = class_rows(nll, text)
    assert sum(r["chars"] for r in rows) == len(text) - 1
    assert sum(r["share"] for r in rows) == pytest.approx(1.0)
    assert sum(r["bits_share"] for r in rows) == pytest.approx(1.0)
    total_bits = sum(r["bits_per_char"] * r["chars"] for r in rows)
    assert total_bits == pytest.approx(nll.sum().item() / math.log(2))
    assert [r["class"] for r in rows] == [c for c in CHAR_CLASSES if any(r["class"] == c for r in rows)]
    with pytest.raises(ValueError, match="one value per character"):
        class_rows(nll[:-1], text)


def test_class_rows_score_each_target_under_its_own_class():
    # Spend a different, known number of nats on each kind of character; every row gets exactly its own.
    text = "ROMEO:\nI'll go; 'tis well-a-day."
    target_class = char_classes(text)[1:]
    nll = (target_class + 1).double() * math.log(2)  # class k costs k+1 bits
    for r in class_rows(nll, text):
        assert r["bits_per_char"] == pytest.approx(CHAR_CLASSES.index(r["class"]) + 1)
        assert r["chars"] == int((target_class == CHAR_CLASSES.index(r["class"])).sum())


@pytest.mark.parametrize("stride", [None, 3])
def test_loss_by_char_class_averages_to_evaluate_text(stride):
    tok = CharTokenizer.from_text(SPEECH)
    torch.manual_seed(2)
    model = GPT(GPTConfig(**{**vars(TINY), "vocab_size": tok.vocab_size})).train()
    rows = loss_by_char_class(model, tok, SPEECH, stride=stride)
    r = evaluate_text(model, tok, SPEECH, stride=stride)
    assert sum(row["bits_per_char"] * row["chars"] for row in rows) / r["chars"] == pytest.approx(r["bits_per_char"])
    assert model.training  # left in the mode it was given


def test_loss_by_char_class_refuses_bpe():
    model, tok = tiny_bpe(SPEECH)
    with pytest.raises(ValueError, match="character-level"):
        loss_by_char_class(model, tok, SPEECH)


def test_bigram_by_char_class_matches_bigram_py():
    train_text, val_text = split_text(SPEECH * 4)
    tok = CharTokenizer.from_text(SPEECH)
    rows = bigram_by_char_class(tok, train_text, val_text)
    table = count_table(torch.tensor(tok.encode(train_text)), tok.vocab_size, 1.0)
    whole = score(table, torch.tensor(tok.encode(val_text)))
    total = sum(r["bits_per_char"] * r["chars"] for r in rows) / sum(r["chars"] for r in rows)
    assert total == pytest.approx(whole["bits_per_char"])


def test_by_class_on_the_command_line(tmp_path):
    text = SPEECH * 3
    data = tmp_path / "speech.txt"
    data.write_text(text, encoding="utf-8")
    train_text, val_text = split_text(text)
    tok = CharTokenizer.from_text(text)
    paths, models = [], []
    for seed in (1, 2):
        torch.manual_seed(seed)
        model = GPT(GPTConfig(**{**vars(TINY), "vocab_size": tok.vocab_size})).eval()
        path = tmp_path / f"char{seed}.pt"
        torch.save({"model": model.state_dict(), "model_config": vars(model.config), "tokenizer": tok.state()}, path)
        paths.append(str(path))
        models.append(model)
    cmd = [sys.executable, os.path.join(ROOT, "evaluate.py"), *paths, "--data", str(data), "--device", "cpu"]
    out = subprocess.run(cmd + ["--by-class"], capture_output=True, text=True, check=True, cwd=ROOT).stdout
    assert out.count("by kind of character predicted") == 2
    first = [loss_by_char_class(m, tok, val_text) for m in models]
    bigram = bigram_by_char_class(tok, train_text, val_text)
    for i, b in enumerate(bigram):
        assert (f"| {b['class']} | {b['share']:.1%} | {b['bits_per_char']:.3f} | "
                f"{first[0][i]['bits_per_char']:.3f} | {first[1][i]['bits_per_char']:.3f} |") in out

    # A BPE checkpoint or --kv-cache: a clear error, not a traceback.
    bpe_model, bpe_tok = tiny_bpe(text)
    bpe_path = tmp_path / "bpe.pt"
    torch.save({"model": bpe_model.state_dict(), "model_config": vars(bpe_model.config),
                "tokenizer": bpe_tok.state()}, bpe_path)
    for args in [[str(bpe_path), "--by-class"], [paths[0], "--by-class", "--kv-cache"]]:
        res = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py"), *args, "--data", str(data),
                              "--device", "cpu"], capture_output=True, text=True, cwd=ROOT)
        assert res.returncode == 2 and "Traceback" not in res.stderr and "--by-class" in res.stderr


# ---- kind of character crossed with context length (--by-class --by-context) ----


def random_class_context(text, T=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    nll = torch.rand(len(text) - 1, generator=g, dtype=torch.float64) * 3
    context = torch.randint(1, T + 1, (len(text) - 1,), generator=g)
    return nll, context


def test_class_context_rows_add_up_to_both_breakdowns():
    text = SPEECH
    nll, context = random_class_context(text)
    cells = class_context_rows(nll, context, text)
    assert all(c["chars"] > 0 for c in cells)
    # Each kind of character's cells average back to its class_rows row ...
    for r in class_rows(nll, text):
        mine = [c for c in cells if c["class"] == r["class"]]
        assert sum(c["chars"] for c in mine) == r["chars"]
        assert sum(c["bits_per_char"] * c["chars"] for c in mine) / r["chars"] == pytest.approx(r["bits_per_char"])
    # ... and the "all" cells are the plain context buckets, covering every target once.
    every = [c for c in cells if c["class"] == "all"]
    assert [c["context"] for c in every] == context_buckets(8)
    assert sum(c["chars"] for c in every) == len(text) - 1
    for c in every:
        lo, hi = c["context"]
        mask = (context >= lo) & (context <= hi)
        assert c["chars"] == int(mask.sum())
        assert c["bits_per_char"] == pytest.approx(nll[mask].mean().item() / math.log(2))
        assert c["stderr"] == pytest.approx((nll[mask] / math.log(2)).std().item() / math.sqrt(c["chars"]))
    with pytest.raises(ValueError, match="one value per character"):
        class_context_rows(nll[:-1], context[:-1], text)
    with pytest.raises(ValueError, match="one value per character"):
        class_context_rows(nll, context[:-1], text)


def test_class_context_rows_put_each_target_in_its_own_cell():
    # Charge every target a known number of bits from its class and its context bucket.
    text = "ROMEO:\nI'll go; 'tis well-a-day. " * 6
    target_class = char_classes(text)[1:]
    context = (torch.arange(len(text) - 1) % 8) + 1                    # 1..8, as back-to-back windows give
    bucket = torch.tensor([next(i for i, (lo, hi) in enumerate(context_buckets(8)) if lo <= c <= hi)
                           for c in context.tolist()])
    nll = ((target_class + 1) + 10 * bucket).double() * math.log(2)
    for c in class_context_rows(nll, context, text):
        if c["class"] == "all":
            continue
        b = context_buckets(8).index(c["context"])
        assert c["bits_per_char"] == pytest.approx(CHAR_CLASSES.index(c["class"]) + 1 + 10 * b)
        assert c["chars"] == int(((target_class == CHAR_CLASSES.index(c["class"])) & (bucket == b)).sum())
        assert c["chars"] == 1 and math.isnan(c["stderr"]) or c["stderr"] == pytest.approx(0.0)


@pytest.mark.parametrize("stride", [None, 3])
def test_loss_by_class_and_context_matches_the_two_breakdowns(stride):
    tok = CharTokenizer.from_text(SPEECH)
    torch.manual_seed(3)
    model = GPT(GPTConfig(**{**vars(TINY), "vocab_size": tok.vocab_size})).train()
    cells = loss_by_class_and_context(model, tok, SPEECH, stride=stride)
    assert model.training  # left in the mode it was given
    for r in loss_by_char_class(model, tok, SPEECH, stride=stride):
        mine = [c for c in cells if c["class"] == r["class"]]
        assert sum(c["bits_per_char"] * c["chars"] for c in mine) / r["chars"] == pytest.approx(r["bits_per_char"])
    every = {c["context"]: c for c in cells if c["class"] == "all"}
    for b in loss_by_context(model, tok, SPEECH, stride=stride):
        assert every[b["context"]]["chars"] == b["targets"]
        assert every[b["context"]]["bits_per_char"] == pytest.approx(b["bits_per_token"])
    bpe_model, bpe_tok = tiny_bpe(SPEECH)
    with pytest.raises(ValueError, match="character-level"):
        loss_by_class_and_context(bpe_model, bpe_tok, SPEECH)


def test_by_class_and_by_context_together_on_the_command_line(tmp_path):
    text = SPEECH * 3
    data = tmp_path / "speech.txt"
    data.write_text(text, encoding="utf-8")
    _, val_text = split_text(text)
    tok = CharTokenizer.from_text(text)
    torch.manual_seed(4)
    model = GPT(GPTConfig(**{**vars(TINY), "vocab_size": tok.vocab_size})).eval()
    path = tmp_path / "char.pt"
    torch.save({"model": model.state_dict(), "model_config": vars(model.config), "tokenizer": tok.state()}, path)
    cmd = [sys.executable, os.path.join(ROOT, "evaluate.py"), str(path), "--data", str(data), "--device", "cpu",
           "--by-class"]
    alone = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT).stdout
    assert "by kind of character and context length" not in alone  # only when both are asked for
    for unit in ("tokens", "chars"):  # the same thing for a character model
        out = subprocess.run(cmd + ["--by-context", unit], capture_output=True, text=True, check=True,
                             cwd=ROOT).stdout
        assert "by kind of character and context length" in out
        cells = loss_by_class_and_context(model, tok, val_text)
        assert "| Character | 1 | 2 | 3-4 | 5-8 |" in out
        for name in (*CHAR_CLASSES, "all"):
            row = [c for c in cells if c["class"] == name]
            if len({c["context"] for c in row}) == 4:  # a row with every bucket filled prints in full
                assert f"| {name} | " + " | ".join(f"{c['bits_per_char']:.3f}" for c in row) + " |" in out
                assert f"| {name} | " + " | ".join(f"{c['chars']:,}" for c in row) + " | " in out


@pytest.mark.skipif(not (os.path.exists(ROPE) and os.path.exists(CKPT) and os.path.exists(DEFAULT_PATH)),
                    reason="trained checkpoints or dataset not present")
def test_by_class_numbers_in_the_readme():
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        train_text, val_text = split_text(f.read())
    rows = {}
    for name, path in [("learned", CKPT), ("rope", ROPE)]:
        model, tok = load_checkpoint(path, "cpu")
        rows[name] = {r["class"]: r for r in loss_by_char_class(model, tok, val_text)}
    rows["bigram"] = {r["class"]: r for r in bigram_by_char_class(tok, train_text, val_text)}
    bpc = {k: {c: round(r["bits_per_char"], 3) for c, r in v.items()} for k, v in rows.items()}
    assert bpc["bigram"]["inside a word, lowercase"] == 3.521
    assert bpc["learned"]["inside a word, lowercase"] == 2.009
    assert bpc["rope"]["inside a word, lowercase"] == 1.864
    assert bpc["rope"]["word start, lowercase"] == 4.000
    assert bpc["rope"]["space"] == 0.643
    # Word starts are about a sixth of the characters but carry about a third of the main model's bits.
    starts = [rows["rope"][c] for c in ("word start, lowercase", "word start, capital")]
    assert round(sum(r["share"] for r in starts), 3) == 0.182
    assert round(sum(r["bits_share"] for r in starts), 3) == 0.339
    # Every kind of character is easier for both GPTs than for the best bigram.
    for c in CHAR_CLASSES:
        assert bpc["rope"][c] < bpc["learned"][c] < bpc["bigram"][c]


@pytest.mark.skipif(not (os.path.exists(ROPE) and os.path.exists(CKPT) and os.path.exists(DEFAULT_PATH)),
                    reason="trained checkpoints or dataset not present")
def test_class_and_context_numbers_in_the_readme():
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        _, val_text = split_text(f.read())
    bpc = {}
    for name, path in [("learned", CKPT), ("rope", ROPE)]:
        model, tok = load_checkpoint(path, "cpu")
        bpc[name] = {(c["class"], c["context"]): round(c["bits_per_char"], 3)
                     for c in loss_by_class_and_context(model, tok, val_text)}
    # Newlines keep getting easier across the whole window ...
    assert bpc["rope"]["newline", (9, 16)] == 1.148 and bpc["rope"]["newline", (33, 64)] == 0.750
    assert bpc["learned"]["newline", (9, 16)] == 1.155 and bpc["learned"]["newline", (33, 64)] == 0.795
    # ... while lowercase word starts stay within 0.01 bits from 9-16 characters of context on.
    for name in ("learned", "rope"):
        starts = [bpc[name]["word start, lowercase", s] for s in [(9, 16), (17, 32), (33, 64)]]
        assert max(starts) - min(starts) < 0.03 and abs(starts[0] - starts[-1]) <= 0.01
    # The "all" row is the README's --by-context table for the learned checkpoint.
    assert [bpc["learned"]["all", s] for s in context_buckets(64)] == [3.662, 3.025, 2.602, 2.393, 2.331, 2.265, 2.267]
