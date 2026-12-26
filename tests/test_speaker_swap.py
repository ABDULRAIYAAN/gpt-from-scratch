import math
import os
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from data import DEFAULT_PATH, split_text
from evaluate import (first_lines, load_checkpoint, loss_by_speaker_swap, pick_swap_speakers,
                      speaker_prose_shares, speaker_swap_bits, speaker_swap_rows)
from model import GPT, GPTConfig
from tokenizer import BPETokenizer, CharTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROPE = os.path.join(ROOT, "checkpoints", "rope.pt")
LEARNED = os.path.join(ROOT, "checkpoints", "ckpt.pt")

# Two verse speeches and a prose one (its second line starts in lowercase), in Tiny Shakespeare's layout.
VERSE = ("BAPTISTA:\nGood morrow, neighbour Gremio.\nGod save you, gentlemen!\n\n"
         "PETRUCHIO:\nAnd you, good sir! Pray, have you not a daughter\nCall'd Katharina, fair and virtuous?\n\n")
PROSE = "GRUMIO:\nGood morrow, neighbour Gremio.\nnay, sir, I will not be merry with you,\nfor I am sad.\nI have.\n\n"
# The validation split starts in the middle of a speech, with no speaker's name before it.
HEADLESS = "and so it ends with him.\nThe second line of it.\n\n"


def tiny_char_model(text, seed=0, block_size=64):
    tok = CharTokenizer.from_text(text)
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=block_size, n_embd=16, n_head=2, n_layer=2, dropout=0.0)
    return GPT(cfg).eval(), tok


def speech(name, *lines):
    return name + ":\n" + "\n".join(lines) + "\n\n"


def test_prose_shares_count_each_speakers_speeches():
    text = HEADLESS + VERSE + PROSE + PROSE + speech("BAPTISTA", "well, sir.")
    assert speaker_prose_shares(text) == {"BAPTISTA": (2, 1), "PETRUCHIO": (1, 0), "GRUMIO": (2, 2)}
    # A block without a name, or a name with no lines after it, is not a speech.
    assert speaker_prose_shares(HEADLESS + "GRUMIO:") == {}


def test_pick_swap_speakers_takes_the_extremes():
    text = (speech("CLOWN", "ha, ha.") * 5 + speech("CLOWN", "Ha!") * 1        # 5 of 6 in prose
            + speech("POMPEY", "aye.") * 3 + speech("POMPEY", "No.") * 3         # 3 of 6
            + speech("KING", "Long live.") * 6                                   # 0 of 6, 6 speeches
            + speech("QUEEN", "Farewell.") * 7                                   # 0 of 7: wins the tie
            + speech("FEW", "so.") * 2                                           # too few speeches
            + speech("FIRST CITIZEN", "we are.") * 6)                            # name too long
    assert pick_swap_speakers(text, k=1, min_speeches=5) == (["CLOWN"], ["QUEEN"])
    assert pick_swap_speakers(text, k=2, min_speeches=5) == (["CLOWN", "POMPEY"], ["QUEEN", "KING"])
    assert pick_swap_speakers(text, k=1, min_speeches=2) == (["FEW"], ["QUEEN"])          # FEW counts now
    assert pick_swap_speakers(text, k=1, min_speeches=5, max_length=13)[0] == ["FIRST CITIZEN"]
    with pytest.raises(ValueError, match="need 6 speakers"):
        pick_swap_speakers(text, k=3, min_speeches=5)
    for bad in [{"k": 0}, {"k": 1.5}, {"min_speeches": True}, {"max_length": -1}]:
        with pytest.raises(ValueError, match="positive integer"):
            pick_swap_speakers(text, **bad)


def test_the_real_speaker_choice_in_tiny_shakespeare():
    if not os.path.exists(DEFAULT_PATH):
        pytest.skip("dataset not present")
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        train_text, _ = split_text(f.read())
    assert pick_swap_speakers(train_text) == (["Clown", "POMPEY", "LUCIO"], ["WARWICK", "YORK", "HASTINGS"])
    shares = speaker_prose_shares(train_text)
    assert shares["Clown"] == (64, 40) and shares["WARWICK"] == (98, 0)


def test_first_lines_find_each_name_and_its_first_line():
    text = HEADLESS + VERSE + PROSE
    got = [(text[a : s - 2], text[s - 2 : s], text[s:j], text[j]) for a, s, j in first_lines(text)]
    assert got == [("BAPTISTA", ":\n", "Good morrow, neighbour Gremio.", "\n"),
                   ("PETRUCHIO", ":\n", "And you, good sir! Pray, have you not a daughter", "\n"),
                   ("GRUMIO", ":\n", "Good morrow, neighbour Gremio.", "\n")]   # the headless speech has none
    a, s, j = first_lines(VERSE)[0]
    assert a == 0                                                               # a name at the very start


def window_bits(model, tok, piece):
    """Bits on each target of piece (T + 1 characters) predicted from the T before it, by hand."""
    ids = torch.tensor(tok.encode(piece))
    with torch.no_grad():
        logp = F.log_softmax(model(ids[None, :-1])[0][0].float(), dim=-1)    # (T, vocab)
    return (-logp[torch.arange(len(ids) - 1), ids[1:]].double() / math.log(2))  # (T,)


def test_swap_bits_match_scoring_the_rebuilt_text_by_hand():
    text = (VERSE + PROSE) * 3                    # the first speeches are too near the start for a full window
    model, tok = tiny_char_model(text + "CLOWN", seed=3)
    T = 64

    def fits(a, s, j):
        lengths = [len(text[a : s - 2]), len("CLOWN"), len("GRUMIO")]
        return a + min(lengths) + 2 + (j - s) + 1 >= T + 1 and max(lengths) + 2 + (j - s) <= T

    scores, left_out = speaker_swap_bits(model, tok, text, ["CLOWN", "GRUMIO"])
    used = [line for line in first_lines(text) if fits(*line)]
    assert left_out == len(first_lines(text)) - len(used) and left_out > 0
    assert len(scores["prose"]) == len(used)
    for row, (a, s, j) in enumerate(used):
        L = j - s
        assert int(scores["length"][row]) == L
        assert bool(scores["prose"][row]) == (text[a : s - 2] == "GRUMIO")
        for col, name in enumerate([text[a : s - 2], "CLOWN", "GRUMIO"]):
            piece = (text[:a] + name + text[s - 2 : j + 1])[-(T + 1):]
            bits = window_bits(model, tok, piece)
            assert scores["newline"][row, col].item() == pytest.approx(bits[-1].item(), abs=1e-6)
            assert scores["line"][row, col].item() == pytest.approx(bits[-(L + 1):].mean().item(), abs=1e-6)
        # Swapping in the speaker's own name changes nothing.
        if text[a : s - 2] == "GRUMIO":
            assert torch.equal(scores["newline"][row, 2], scores["newline"][row, 0])


def test_a_name_that_does_not_fit_leaves_the_line_out():
    text = HEADLESS + (VERSE + PROSE) * 3
    model, tok = tiny_char_model(text, seed=0)
    _, short = speaker_swap_bits(model, tok, text, ["GRUMIO"])
    # "And you, good sir! Pray, have you not a daughter" is 48 characters: a 15-character name and
    # ":\n" next to it make 65, one more than the window.
    scores, long = speaker_swap_bits(model, tok, text, ["BAPTISTABAPTIST"])
    assert long == short + 3                                            # PETRUCHIO's three first lines
    assert (scores["length"] < 48).all()
    with pytest.raises(ValueError, match="no first line"):
        speaker_swap_bits(model, tok, text, ["GRUMIO"], window=16)


def test_swap_bits_refuse_bad_input_and_leave_the_mode_alone():
    text = HEADLESS + (VERSE + PROSE) * 3
    model, tok = tiny_char_model(text, seed=0)
    model.train()
    speaker_swap_bits(model, tok, text, ["GRUMIO"])
    assert model.training
    for bad in [[], [""], ["TWO\nLINES"], "GRUMIO", [3]]:
        with pytest.raises(ValueError, match="names must be"):
            speaker_swap_bits(model, tok, text, bad)
    with pytest.raises(ValueError, match="not in vocabulary"):
        speaker_swap_bits(model, tok, text, ["ZEB"])                    # no "Z" in this text
    with pytest.raises(ValueError, match="window"):
        speaker_swap_bits(model, tok, text, ["GRUMIO"], window=65)
    bpe = BPETokenizer.train(text, 280)
    torch.manual_seed(0)
    bpe_model = GPT(GPTConfig(vocab_size=bpe.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=2, dropout=0.0))
    with pytest.raises(ValueError, match="character-level"):
        speaker_swap_bits(bpe_model, bpe, text, ["GRUMIO"])


def test_rows_find_a_planted_speaker_effect():
    # 4 verse lines and 2 prose lines. Under the prose speaker's name ("P"), prose newlines are
    # exactly 1 bit cheaper and verse ones 0.5 dearer than under the verse speaker's ("V").
    g = torch.Generator().manual_seed(0)
    own = torch.rand(6, generator=g, dtype=torch.float64)
    prose = torch.tensor([False, False, True, False, True, False])
    shift = torch.where(prose, -0.5, 0.25).double()
    newline = torch.stack([own, own + shift, own - shift, own + 0.1], dim=1)    # own, P, V, other
    line = torch.stack([own, own + 0.01, own - 0.01, own], dim=1)
    rows = speaker_swap_rows({"prose": prose, "length": torch.full((6,), 30), "newline": newline, "line": line},
                             ["P", "V", "O"], ["P"], ["V"])
    by = {(r["name"], r["speeches"]): r for r in rows}
    assert [r["name"] for r in rows[:5]] == ["own name", "P", "V", "O", "prose speakers - verse speakers"]
    assert by["own name", "prose"]["count"] == 2 and by["own name", "verse"]["count"] == 4
    assert by["own name", "verse"]["newline"] == pytest.approx(own[~prose].mean().item())
    assert by["own name", "verse"]["newline_vs_own"] == 0
    assert by["P", "prose"]["newline_vs_own"] == pytest.approx(-0.5)
    assert by["V", "verse"]["newline_vs_own"] == pytest.approx(-0.25)
    assert by["O", "verse"]["newline_vs_own"] == pytest.approx(0.1)
    gap = by["prose speakers - verse speakers", "prose"]
    assert gap["newline"] == pytest.approx(-1.0) and gap["newline_stderr"] == pytest.approx(0.0, abs=1e-12)
    assert gap["line"] == pytest.approx(0.02)
    assert by["prose speakers - verse speakers", "verse"]["newline"] == pytest.approx(0.5)
    # With no prose lines there are only verse rows.
    rows = speaker_swap_rows({"prose": torch.zeros(6, dtype=torch.bool), "newline": newline, "line": line},
                             ["P", "V", "O"], ["P"], ["V"])
    assert {r["speeches"] for r in rows} == {"verse"}
    with pytest.raises(ValueError, match="among names"):
        speaker_swap_rows({"prose": prose, "newline": newline, "line": line}, ["P", "V", "O"], ["X"], ["V"])
    with pytest.raises(ValueError, match="non-empty"):
        speaker_swap_rows({"prose": prose, "newline": newline, "line": line}, ["P", "V", "O"], [], ["V"])


def test_swap_speaker_on_the_command_line(tmp_path):
    # Enough speeches by each speaker that pick_swap_speakers can find 3 a side with 40 or more.
    names = ["CLOWN", "POMPEY", "LUCIO", "WARWICK", "YORK", "HASTINGS"]
    text = "".join(speech(n, "nay, good sir, I will not." if i < 3 else "I will not, good sir.") * 45
                   for i, n in enumerate(names))
    text = (HEADLESS + VERSE + PROSE) * 4 + text + (VERSE + PROSE) * 40
    data = tmp_path / "play.txt"
    data.write_text(text, encoding="utf-8")
    train_text, val_text = split_text(text)
    model, tok = tiny_char_model(text, seed=7)
    path = tmp_path / "char.pt"
    torch.save({"model": model.state_dict(), "model_config": vars(model.config), "tokenizer": tok.state()}, path)
    cmd = [sys.executable, os.path.join(ROOT, "evaluate.py"), str(path), "--data", str(data), "--device", "cpu"]
    plain = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT).stdout
    assert "re-scored with another speaker's name" not in plain           # only when asked for
    out = subprocess.run(cmd + ["--swap-speaker"], capture_output=True, text=True, check=True, cwd=ROOT).stdout
    prose_names, verse_names, rows, left_out = loss_by_speaker_swap(model, tok, train_text, val_text)
    assert prose_names == ["CLOWN", "LUCIO", "POMPEY"]           # all in prose every time: ties go by name
    assert f"{left_out:,} first lines left out" in out
    assert "Prose speakers, with the share of their training speeches in prose: CLOWN (100% of 45)" in out
    assert "Verse speakers: " + ", ".join(f"{n} (0% of" for n in verse_names[:1]) in out
    for r in rows:
        assert (f" {r['count']:,} | {r['newline']:.3f} | {r['newline_vs_own']:+.3f} ({r['newline_vs_stderr']:.3f}) |"
                in out)
    res = subprocess.run(cmd + ["--swap-speaker", "--kv-cache"], capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 2 and "Traceback" not in res.stderr and "--swap-speaker" in res.stderr

    bpe = BPETokenizer.train(text, 280)
    torch.manual_seed(0)
    bpe_model = GPT(GPTConfig(vocab_size=bpe.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=2, dropout=0.0))
    bpe_path = tmp_path / "bpe.pt"
    torch.save({"model": bpe_model.state_dict(), "model_config": vars(bpe_model.config), "tokenizer": bpe.state()},
               bpe_path)
    res = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py"), str(bpe_path), "--swap-speaker",
                          "--data", str(data), "--device", "cpu"], capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 2 and "Traceback" not in res.stderr and "--swap-speaker" in res.stderr


@pytest.mark.skipif(not (os.path.exists(ROPE) and os.path.exists(LEARNED) and os.path.exists(DEFAULT_PATH)),
                    reason="trained checkpoints or dataset not present")
def test_speaker_swap_numbers_in_the_readme():
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        train_text, val_text = split_text(f.read())
    model, tok = load_checkpoint(ROPE, "cpu")
    _, _, rows, left_out = loss_by_speaker_swap(model, tok, train_text, val_text)
    by = {(r["name"], r["speeches"]): r for r in rows}
    gap = "prose speakers - verse speakers"
    assert left_out == 7
    assert by["own name", "prose"]["count"] == 104 and by["own name", "verse"]["count"] == 809
    assert by["own name", "prose"]["newline"] == pytest.approx(2.449, abs=0.002)    # as --by-speech-line has it
    assert by["own name", "verse"]["newline"] == pytest.approx(0.962, abs=0.002)
    assert by[gap, "prose"]["newline"] == pytest.approx(0.001, abs=0.002)
    assert by[gap, "prose"]["newline_stderr"] == pytest.approx(0.009, abs=0.002)
    assert by[gap, "verse"]["newline"] == pytest.approx(0.023, abs=0.002)
    assert by["Clown", "verse"]["newline_vs_own"] == pytest.approx(0.149, abs=0.002)
    assert by["WARWICK", "verse"]["newline_vs_own"] == pytest.approx(0.138, abs=0.002)
    assert by["LUCIO", "verse"]["newline_vs_own"] == pytest.approx(-0.021, abs=0.002)
    assert by[gap, "prose"]["line"] == pytest.approx(-0.004, abs=0.002)
    # The learned-position model goes the wrong way: prose speakers' names make prose newlines dearer.
    model, tok = load_checkpoint(LEARNED, "cpu")
    _, _, rows, _ = loss_by_speaker_swap(model, tok, train_text, val_text)
    by = {(r["name"], r["speeches"]): r for r in rows}
    assert by["own name", "prose"]["newline"] == pytest.approx(2.983, abs=0.002)
    assert by[gap, "prose"]["newline"] == pytest.approx(0.263, abs=0.002)
    assert by[gap, "verse"]["newline"] == pytest.approx(0.057, abs=0.002)
    # With 5 names a side the main model's gap on prose lines is -0.018: the right way, but small.
    p5, v5 = pick_swap_speakers(train_text, k=5)
    assert p5[3:] == ["Shepherd", "MERCUTIO"] and v5[3:] == ["JULIET", "CLARENCE"]
    model, tok = load_checkpoint(ROPE, "cpu")
    scores, _ = speaker_swap_bits(model, tok, val_text, p5 + v5)
    by = {(r["name"], r["speeches"]): r for r in speaker_swap_rows(scores, p5 + v5, p5, v5)}
    assert by[gap, "prose"]["newline"] == pytest.approx(-0.018, abs=0.002)
