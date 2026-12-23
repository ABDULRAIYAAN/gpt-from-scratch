import math
import os
import subprocess
import sys

import pytest
import torch

from data import DEFAULT_PATH, split_text
from evaluate import (LINE_ENDS, NEWLINE_KINDS, class_rows, line_end_rows, load_checkpoint, loss_by_char_class,
                      loss_by_newline, newline_kinds, newline_rows)
from model import GPT, GPTConfig
from tokenizer import BPETokenizer, CharTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROPE = os.path.join(ROOT, "checkpoints", "rope.pt")

# A few speeches in Tiny Shakespeare's layout, with a line of verse that ends in a colon
# (not a speaker's name, since no blank line comes before it) and a one-line speech.
PLAY = ("GREMIO:\nGood morrow, neighbour Baptista.\n\n"
        "BAPTISTA:\nGood morrow, neighbour Gremio.\nGod save you, gentlemen!\n\n"
        "PETRUCHIO:\nAnd you, good sir! Pray, have you not a daughter\nCall'd Katharina, and I say:\n"
        "fair and virtuous?\n\nBAPTISTA:\nI have.\n\n")

SPEAKER, GOES_ON, SPEECH_END, BLANK = range(4)


def tiny_char_model(text, seed=0, block_size=8):
    tok = CharTokenizer.from_text(text)
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=block_size, n_embd=16, n_head=2, n_layer=2, dropout=0.0)
    return GPT(cfg).eval(), tok


def random_nll_context(text, T=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    nll = torch.rand(len(text) - 1, generator=g, dtype=torch.float64) * 3
    context = torch.randint(1, T + 1, (len(text) - 1,), generator=g)
    context = torch.minimum(context, torch.arange(1, len(text)))  # target j can see at most j characters
    return nll, context


def test_newline_kinds_label_each_newline_by_where_it_falls():
    kinds, prev = newline_kinds(PLAY)
    newlines = [i for i, ch in enumerate(PLAY) if ch == "\n"]
    assert (kinds >= 0).nonzero().flatten().tolist() == newlines  # every newline and nothing else
    lines = PLAY.split("\n")[:-1]                                  # the line each newline ends
    expected = [SPEAKER, SPEECH_END, BLANK,
                SPEAKER, GOES_ON, SPEECH_END, BLANK,
                SPEAKER, GOES_ON, GOES_ON, SPEECH_END, BLANK,
                SPEAKER, SPEECH_END, BLANK]
    assert [int(kinds[i]) for i in newlines] == expected, list(zip(lines, kinds[newlines].tolist()))
    # "Call'd Katharina, and I say:" ends in a colon but is a line of verse, not a name.
    say = PLAY.index("I say:\n") + len("I say:")
    assert kinds[say] == GOES_ON
    # prev points at the newline before each character's line (-1 on the first line).
    for i in range(len(PLAY)):
        assert prev[i] == PLAY.rfind("\n", 0, i)
    # The line length i - prev - 1 is the characters on the line before its newline.
    for i, line in zip(newlines, lines):
        assert i - prev[i] - 1 == len(line)


def test_a_name_at_the_very_start_and_a_newline_at_the_very_end():
    kinds, _ = newline_kinds("ROMEO:\nO, she doth teach the torches\n")
    assert kinds[6] == SPEAKER          # a name with nothing before it
    assert kinds[-1] == SPEECH_END      # the text ends here, so the speech does too
    kinds, _ = newline_kinds("\nROMEO:\n")
    assert kinds[0] == BLANK and kinds[7] == SPEAKER
    assert (newline_kinds("no newline at all")[0] == -1).all()


def test_newline_rows_add_up_and_match_the_newline_row_of_by_class():
    nll, context = random_nll_context(PLAY)
    rows = {r["kind"]: r for r in newline_rows(nll, context, PLAY)}
    every = rows.pop("all newlines")
    newline = next(r for r in class_rows(nll, PLAY) if r["class"] == "newline")
    assert every["count"] == newline["chars"]
    assert every["bits_per_char"] == pytest.approx(newline["bits_per_char"])
    assert every["bits_share"] == pytest.approx(newline["bits_share"])
    # The kinds split the newlines between them, and each one's two sides add back up to it.
    assert list(rows) == [k for k in NEWLINE_KINDS if k in rows]
    assert sum(r["count"] for r in rows.values()) == every["count"]
    assert sum(r["share"] for r in rows.values()) == pytest.approx(1.0)
    assert sum(r["bits_share"] for r in rows.values()) == pytest.approx(every["bits_share"])
    for r in [*rows.values(), every]:
        sides = [s for s in (r["in_view"], r["out_of_view"]) if s]
        assert sum(s["count"] for s in sides) == r["count"]
        assert sum(s["count"] * s["bits_per_char"] for s in sides) / r["count"] == pytest.approx(r["bits_per_char"])
    assert rows["blank line"]["out_of_view"] is None  # the newline just before it is always in view
    assert rows["blank line"]["line_length"] == 0
    with pytest.raises(ValueError, match="one value per character"):
        newline_rows(nll[:-1], context[:-1], PLAY)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_in_view_means_the_context_reaches_back_to_the_line_start(seed):
    text = PLAY * 2
    nll, context = random_nll_context(text, T=48, seed=seed)
    kinds, _ = newline_kinds(text)
    # Charge each newline 1 bit if its context holds the newline before its line (or reaches
    # the start of the text), and 3 bits if it doesn't, found by looking at the text itself.
    for j in range(1, len(text)):
        c = int(context[j - 1])
        seen = "\n" in text[j - c : j] or j == c
        nll[j - 1] = (1.0 if seen else 3.0) * math.log(2)
    for r in newline_rows(nll, context, text):
        if r["in_view"]:
            assert r["in_view"]["bits_per_char"] == pytest.approx(1.0)
        if r["out_of_view"]:
            assert r["out_of_view"]["bits_per_char"] == pytest.approx(3.0)
    assert any(r["out_of_view"] for r in newline_rows(nll, context, text))  # both sides get used
    for r in line_end_rows(nll, context, text):
        # bits are 1 in view and 3 out of view, so the mean gives the share in view
        assert r["bits_per_char"] == pytest.approx(3 - 2 * r["in_view"])


def test_line_end_rows_bucket_the_line_ends_by_line_length():
    text = PLAY * 3
    nll, context = random_nll_context(text)
    kinds, prev = newline_kinds(text)
    j = torch.arange(1, len(text))
    line_len = (j - prev[1:] - 1).double()
    nll = line_len * math.log(2)                       # each target costs its line length in bits
    rows = line_end_rows(nll, context, text, width=8)
    ends = [i for i in range(len(text)) if int(kinds[i]) in LINE_ENDS]
    assert sum(r["count"] for r in rows) == len(ends)  # every line end once, nothing else
    for r in rows:
        lo, hi = r["length"]
        assert hi - lo == 7 and (lo - 1) % 8 == 0
        mine = [i - int(prev[i]) - 1 for i in ends if lo <= i - int(prev[i]) - 1 <= hi]
        assert r["count"] == len(mine)
        assert r["bits_per_char"] == pytest.approx(sum(mine) / len(mine))
        assert 0.0 <= r["in_view"] <= 1.0
    assert line_end_rows(nll[:5], context[:5], text[:6]) == []  # "GREMIO" has no line ends


@pytest.mark.parametrize("stride", [None, 3])
def test_loss_by_newline_matches_loss_by_char_class(stride):
    text = PLAY * 3
    model, tok = tiny_char_model(text, seed=5)
    model.train()
    kinds, lengths = loss_by_newline(model, tok, text, stride=stride)
    assert model.training  # left in the mode it was given
    every = next(r for r in kinds if r["kind"] == "all newlines")
    newline = next(r for r in loss_by_char_class(model, tok, text, stride=stride) if r["class"] == "newline")
    assert every["count"] == newline["chars"]
    assert every["bits_per_char"] == pytest.approx(newline["bits_per_char"])
    line_ends = sum(r["count"] for r in kinds if r["kind"] in [NEWLINE_KINDS[k] for k in LINE_ENDS])
    assert sum(r["count"] for r in lengths) == line_ends


def test_loss_by_newline_sees_line_starts_only_inside_its_window():
    # With an 8-character window and stride 1, a line end is in view exactly when the line
    # is shorter than 8 characters, so the "I have." line is and the long ones aren't.
    text = PLAY * 2
    model, tok = tiny_char_model(text, seed=6, block_size=8)
    _, lengths = loss_by_newline(model, tok, text, stride=1)
    for r in lengths:
        lo, hi = r["length"]
        if hi < 8:
            assert r["in_view"] == 1.0
        elif lo >= 8:
            assert r["in_view"] == 0.0


def test_loss_by_newline_refuses_bpe():
    tok = BPETokenizer.train(PLAY * 3, 280)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=2, dropout=0.0))
    with pytest.raises(ValueError, match="character-level"):
        loss_by_newline(model, tok, PLAY)


def test_by_newline_on_the_command_line(tmp_path):
    text = PLAY * 12
    data = tmp_path / "play.txt"
    data.write_text(text, encoding="utf-8")
    _, val_text = split_text(text)
    model, tok = tiny_char_model(text, seed=7)
    path = tmp_path / "char.pt"
    torch.save({"model": model.state_dict(), "model_config": vars(model.config), "tokenizer": tok.state()}, path)
    cmd = [sys.executable, os.path.join(ROOT, "evaluate.py"), str(path), "--data", str(data), "--device", "cpu"]
    plain = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT).stdout
    assert "newlines by where they fall" not in plain  # only when asked for
    out = subprocess.run(cmd + ["--by-newline", "--window", "6"], capture_output=True, text=True, check=True,
                         cwd=ROOT).stdout
    assert "newlines by where they fall (6-character window" in out
    kinds, lengths = loss_by_newline(model, tok, val_text, window=6)
    for r in kinds:
        assert f"| {r['kind']} | {r['count']:,} | {r['share']:.1%} |" in out
        assert f"| {r['bits_per_char']:.3f} | {r['stderr']:.3f} |" in out
    for r in lengths:
        lo, hi = r["length"]
        assert f"| {lo}-{hi} | {r['count']:,} | {r['bits_per_char']:.3f} |" in out

    # A BPE checkpoint or --kv-cache: a clear error, not a traceback.
    bpe = BPETokenizer.train(text, 280)
    torch.manual_seed(0)
    bpe_model = GPT(GPTConfig(vocab_size=bpe.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=2, dropout=0.0))
    bpe_path = tmp_path / "bpe.pt"
    torch.save({"model": bpe_model.state_dict(), "model_config": vars(bpe_model.config), "tokenizer": bpe.state()},
               bpe_path)
    for args in [[str(bpe_path), "--by-newline"], [str(path), "--by-newline", "--kv-cache"]]:
        res = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py"), *args, "--data", str(data),
                              "--device", "cpu"], capture_output=True, text=True, cwd=ROOT)
        assert res.returncode == 2 and "Traceback" not in res.stderr and "--by-newline" in res.stderr


@pytest.mark.skipif(not (os.path.exists(ROPE) and os.path.exists(DEFAULT_PATH)),
                    reason="trained checkpoint or dataset not present")
def test_newline_numbers_in_the_readme():
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        _, val_text = split_text(f.read())
    model, tok = load_checkpoint(ROPE, "cpu")
    kinds, _ = loss_by_newline(model, tok, val_text)
    rows = {r["kind"]: r for r in kinds}
    assert [rows[k]["count"] for k in NEWLINE_KINDS] == [939, 1676, 921, 939]
    assert round(rows["all newlines"]["bits_per_char"], 3) == 0.925  # the newline row of --by-class
    assert round(rows["after a speaker's name"]["bits_per_char"], 3) == 0.015
    assert round(rows["end of a line, speech goes on"]["bits_per_char"], 3) == 1.906
    assert round(rows["end of a speech"]["bits_per_char"], 3) == 0.419
    assert round(rows["blank line"]["bits_per_char"], 3) == 0.581
    # Lines that go on carry 77% of the newline bits on 37% of the newlines.
    share = rows["end of a line, speech goes on"]["bits_share"] / rows["all newlines"]["bits_share"]
    assert round(share, 2) == 0.77
