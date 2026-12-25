import math
import os
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from data import DEFAULT_PATH, split_text
from evaluate import (LINE_ENDS, line_feature_rows, load_checkpoint, loss_by_speech_line, newline_kinds,
                      per_target_nll, prose_speeches, speech_line_positions, speech_line_rows)
from model import GPT, GPTConfig
from tokenizer import BPETokenizer, CharTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROPE = os.path.join(ROOT, "checkpoints", "rope.pt")
LEARNED = os.path.join(ROOT, "checkpoints", "ckpt.pt")

# Verse speeches in Tiny Shakespeare's layout.
VERSE = ("BAPTISTA:\nGood morrow, neighbour Gremio.\nGod save you, gentlemen!\n\n"
         "PETRUCHIO:\nAnd you, good sir! Pray, have you not a daughter\nCall'd Katharina, fair and virtuous?\n\n")
# A prose speech: its second line starts in lowercase, and its first line is the same as the
# first line of BAPTISTA's verse speech above, so the two are compared with each other.
PROSE = "GRUMIO:\nGood morrow, neighbour Gremio.\nnay, sir, I will not be merry with you,\nfor I am sad.\nI have.\n\n"
# The validation split starts in the middle of a speech, with no speaker's name before it.
HEADLESS = "and so it ends with him.\nThe second line of it.\n\n"


def line_ends(text):
    """(target index, line) for every newline that ends a line of a speech."""
    kinds, prev = newline_kinds(text)
    return [(i - 1, text[int(prev[i]) + 1 : i]) for i in range(1, len(text)) if int(kinds[i]) in LINE_ENDS]


def full_view(text):
    """Context lengths where every target can see the whole text before it."""
    return torch.arange(1, len(text))


def tiny_char_model(text, seed=0, block_size=8):
    tok = CharTokenizer.from_text(text)
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=block_size, n_embd=16, n_head=2, n_layer=2, dropout=0.0)
    return GPT(cfg).eval(), tok


def test_positions_count_the_lines_after_each_name():
    text = HEADLESS + VERSE + PROSE
    position, lower = speech_line_positions(text)
    ends = {text[int(newline_kinds(text)[1][t + 1]) + 1 : t + 1]: t + 1 for t, _ in line_ends(text)}
    got = {line: (int(position[i]), int(lower[i])) for line, i in ends.items()}
    nay = text.index("nay, sir")
    assert got == {
        "and so it ends with him.": (0, -1),              # no name before it: place unknown
        "The second line of it.": (0, -1),
        "Good morrow, neighbour Gremio.": (1, -1),       # BAPTISTA's, then GRUMIO's (same line, last one wins)
        "God save you, gentlemen!": (2, -1),
        "And you, good sir! Pray, have you not a daughter": (1, -1),
        "Call'd Katharina, fair and virtuous?": (2, -1),
        "nay, sir, I will not be merry with you,": (2, nay),  # its own start is the clue
        "for I am sad.": (3, text.index("for I am sad")),
        "I have.": (4, text.index("for I am sad")),     # the latest lowercase start so far
    }
    # Only line-ending newlines get a place, and every one after a name gets one.
    kinds, _ = newline_kinds(text)
    assert set((position > 0).nonzero().flatten().tolist()) == {t + 1 for t, _ in line_ends(text)
                                                                 if t + 1 > len(HEADLESS)}
    assert (lower[position == 0] == -1).all()
    # A name restarts the count, a blank line stops it until the next name.
    position, _ = speech_line_positions(VERSE + HEADLESS + VERSE)
    assert sorted(position[position > 0].tolist()) == [1, 1, 1, 1, 2, 2, 2, 2]


def test_residuals_are_zero_when_bits_only_depend_on_line_length_and_kind_of_end():
    text = (VERSE + PROSE) * 3
    kinds, _ = newline_kinds(text)
    nll = torch.rand(len(text) - 1, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    for t, line in line_ends(text):
        nll[t] = 0.1 * len(line) - (1.0 if kinds[t + 1] == LINE_ENDS[1] else 0.0)
    rows, left_out = speech_line_rows(nll, full_view(text), text)
    assert left_out == 0 and {r["speeches"] for r in rows} == {"verse", "prose"}
    for r in rows:
        assert abs(r["vs_same"]) < 1e-12
        for side in ("clue_in_view", "no_clue"):
            if r[side] is not None:
                assert abs(r[side]["vs_same"]) < 1e-12


def test_a_planted_first_line_prose_effect_shows_up():
    text = (VERSE + PROSE) * 3
    position, _ = speech_line_positions(text)
    prose = prose_speeches(text)
    nll = torch.ones(len(text) - 1, dtype=torch.float64)
    for t, line in line_ends(text):
        bits = 0.1 * len(line) + (2.0 if prose[t + 1] and position[t + 1] == 1 else 0.0)
        nll[t] = bits * math.log(2)                     # per_target_nll gives nats
    rows, _ = speech_line_rows(nll, full_view(text), text)
    by = {(r["line"], r["speeches"]): r for r in rows}
    # Three prose and three verse copies of the same first line: +2 against their average of +1.
    assert by["1", "prose"]["vs_same"] == pytest.approx(1.0)
    assert by["1", "prose"]["count"] == 3 and by["1", "prose"]["bits_per_char"] == pytest.approx(5.0)
    assert by["1", "verse"]["vs_same"] < 0   # the other side of the same groups
    assert by["2", "prose"]["vs_same"] == pytest.approx(0.0, abs=1e-12)
    # The first prose line has no lowercase line start before it, so its clue is never in view.
    assert by["1", "prose"]["clue_in_view"] is None and by["1", "prose"]["no_clue"]["count"] == 3
    # Verse speeches have no lowercase line starts at all.
    assert all(r["clue_in_view"] is None for r in rows if r["speeches"] == "verse")


def test_rows_cover_every_shared_line_end_with_a_known_place():
    text = HEADLESS + (VERSE + PROSE) * 4
    nll = torch.rand(len(text) - 1, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    rows, _ = speech_line_rows(nll, full_view(text), text, max_position=3)
    position, _ = speech_line_positions(text)
    assert [r["line"] for r in rows if r["speeches"] == "prose"] == ["1", "2", "3 or later", "all"]
    every = {r["speeches"]: r for r in rows if r["line"] == "all"}
    # Every line here has a partner of the same length and kind, except the headless ones.
    placed = [t for t, _ in line_ends(text) if position[t + 1] > 0]
    assert every["verse"]["count"] + every["prose"]["count"] == len(placed)
    assert sum(r["count"] for r in rows if r["line"] != "all") == len(placed)
    for r in rows:   # the clue split adds back up
        parts = [r[s]["count"] for s in ("clue_in_view", "no_clue") if r[s] is not None]
        assert sum(parts) == r["count"]
        assert r["bits_per_char"] == pytest.approx(
            sum(r[s]["count"] * r[s]["bits_per_char"] for s in ("clue_in_view", "no_clue") if r[s]) / r["count"])


def test_clue_in_view_matches_looking_at_the_context_text():
    text = (VERSE + PROSE) * 4
    gen = torch.Generator().manual_seed(2)
    context = torch.minimum(torch.randint(1, 80, (len(text) - 1,), generator=gen), full_view(text))
    nll = torch.ones(len(text) - 1, dtype=torch.float64)
    rows, left_out = speech_line_rows(nll, context, text)
    # By hand: keep the line ends whose line start was in view, then group them by line
    # length and kind of end and drop the groups of one, as the residuals do.
    kinds, prev = newline_kinds(text)
    prose = prose_speeches(text)
    kept = []
    for t, line in line_ends(text):
        j, c = t + 1, int(context[t])
        if j - c <= max(int(prev[j]), 0):
            kept.append((j, c, len(line), int(kinds[j])))
    assert left_out == len(line_ends(text)) - len(kept)
    groups = [(n, k) for _, _, n, k in kept]
    shared = [x for x in kept if groups.count((x[2], x[3])) > 1]
    # A prose line end sees its clue if, inside text[j-c : j], a line of its own speech
    # (after the speaker's name) starts with a lowercase letter.
    expected = 0
    for j, c, _, _ in shared:
        if not prose[j]:
            continue
        name_end = text.rindex(":\n", 0, j) + 1           # the newline after the speaker's name
        starts = [s for s in range(name_end + 1, j) if text[s - 1] == "\n"]
        expected += any(s >= j - c and text[s].islower() for s in starts)
    every = {r["speeches"]: r for r in rows if r["line"] == "all"}
    got = every["prose"]["clue_in_view"]
    assert expected > 0 and got is not None and got["count"] == expected
    assert every["verse"]["count"] + every["prose"]["count"] == len(shared)


def test_bad_arguments_are_refused():
    text = VERSE
    nll, context = torch.ones(len(text) - 1, dtype=torch.float64), full_view(text)
    for bad in (0, -1, 2.5, True, "5"):
        with pytest.raises(ValueError, match="max_position"):
            speech_line_rows(nll, context, text, max_position=bad)
    with pytest.raises(ValueError, match="one value per character"):
        speech_line_rows(nll[:-1], context[:-1], text)
    # One character of context: no line start is in view, so everything is left out.
    rows, left_out = speech_line_rows(nll, torch.ones_like(context), text)
    assert rows == [] and left_out == len(line_ends(text))


def test_the_refactor_kept_line_feature_rows_the_same():
    # line_feature_rows now shares its residual code with speech_line_rows. Grouping by
    # syllables over the same text must still add up to zero over the shared lines.
    text = (VERSE + PROSE) * 3
    nll = torch.rand(len(text) - 1, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    rows, _ = line_feature_rows(nll, full_view(text), text, "syllables")
    assert sum(r["count"] * r["vs_same_length"] for r in rows) == pytest.approx(0.0, abs=1e-9)


def test_loss_by_speech_line_matches_per_target_nll():
    text = (VERSE + PROSE) * 2
    model, tok = tiny_char_model(text, seed=3, block_size=16)
    model.train()
    rows, left_out = loss_by_speech_line(model, tok, text, stride=1)
    assert model.training  # left as it was
    nll, context = per_target_nll(model, torch.tensor(tok.encode(text)), stride=1)
    expected, expected_left_out = speech_line_rows(nll, context, text)
    assert left_out == expected_left_out == sum(len(line) >= 16 for _, line in line_ends(text))
    assert len(rows) == len(expected)
    for r, e in zip(rows, expected):
        assert (r["line"], r["speeches"], r["count"]) == (e["line"], e["speeches"], e["count"])
        assert r["vs_same"] == pytest.approx(e["vs_same"], abs=1e-9)


def test_loss_by_speech_line_refuses_bpe():
    tok = BPETokenizer.train((VERSE + PROSE) * 3, 280)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=2, dropout=0.0))
    with pytest.raises(ValueError, match="character-level"):
        loss_by_speech_line(model, tok, VERSE)


def test_by_speech_line_on_the_command_line(tmp_path):
    text = (VERSE + PROSE) * 12
    data = tmp_path / "play.txt"
    data.write_text(text, encoding="utf-8")
    _, val_text = split_text(text)
    model, tok = tiny_char_model(text, seed=7, block_size=64)
    path = tmp_path / "char.pt"
    torch.save({"model": model.state_dict(), "model_config": vars(model.config), "tokenizer": tok.state()}, path)
    cmd = [sys.executable, os.path.join(ROOT, "evaluate.py"), str(path), "--data", str(data), "--device", "cpu"]
    plain = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT).stdout
    assert "place in its speech" not in plain  # only when asked for
    out = subprocess.run(cmd + ["--by-speech-line", "--stride", "1"], capture_output=True, text=True, check=True,
                         cwd=ROOT).stdout
    rows, left_out = loss_by_speech_line(model, tok, val_text, stride=1)
    assert f"by the line's place in its speech (64-character window; {left_out:,} line ends left out" in out
    assert "prose speeches only, by whether the prediction could see" in out
    for r in rows:
        assert f" {r['count']:,} | {r['bits_per_char']:.3f} | {r['vs_same']:+.3f} ({r['vs_stderr']:.3f}) |" in out

    bpe = BPETokenizer.train(text, 280)
    torch.manual_seed(0)
    bpe_model = GPT(GPTConfig(vocab_size=bpe.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=2, dropout=0.0))
    bpe_path = tmp_path / "bpe.pt"
    torch.save({"model": bpe_model.state_dict(), "model_config": vars(bpe_model.config), "tokenizer": bpe.state()},
               bpe_path)
    for args in [[str(bpe_path), "--by-speech-line"], [str(path), "--by-speech-line", "--kv-cache"]]:
        res = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py"), *args, "--data", str(data),
                              "--device", "cpu"], capture_output=True, text=True, cwd=ROOT)
        assert res.returncode == 2 and "Traceback" not in res.stderr and "--by-speech-line" in res.stderr


def line_end_scores(path, val_text):
    """per_target_nll with --window 64 --stride 1, filled in for the line ends only. With stride 1
    each target is predicted from the (up to) 64 characters before it, so one forward pass per
    line end gives the same numbers as scoring the whole split, in seconds instead of minutes."""
    model, tok = load_checkpoint(path, "cpu")
    model.eval()                                                           # no dropout, as per_target_nll scores
    ids = torch.tensor(tok.encode(val_text))
    T = model.config.block_size
    nll = torch.zeros(len(ids) - 1, dtype=torch.float64)
    context = torch.clamp(torch.arange(1, len(ids)), max=T)               # (N-1,) what --window 64 --stride 1 gives
    targets = [t for t, _ in line_ends(val_text)]
    with torch.no_grad():
        for t in [t for t in targets if t + 1 < T]:                       # too near the start for a full window
            logp = F.log_softmax(model(ids[None, : t + 1])[0][0, -1].float(), dim=-1)
            nll[t] = -logp[ids[t + 1]].double()
        full = [t for t in targets if t + 1 >= T]
        for i in range(0, len(full), 256):
            chunk = full[i : i + 256]
            x = torch.stack([ids[t + 1 - T : t + 1] for t in chunk])       # (b, T)
            logp = F.log_softmax(model(x)[0][:, -1].float(), dim=-1)       # (b, vocab)
            nll[chunk] = -logp[torch.arange(len(chunk)), ids[[t + 1 for t in chunk]]].double()
    return nll, context


@pytest.mark.skipif(not (os.path.exists(ROPE) and os.path.exists(LEARNED) and os.path.exists(DEFAULT_PATH)),
                    reason="trained checkpoints or dataset not present")
def test_speech_line_numbers_in_the_readme():
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        _, val_text = split_text(f.read())
    rows, left_out = speech_line_rows(*line_end_scores(ROPE, val_text), val_text)
    by = {(r["line"], r["speeches"]): r for r in rows}
    assert left_out == 0
    assert by["1", "prose"]["count"] == 104 and by["1", "verse"]["count"] == 812
    assert by["1", "prose"]["bits_per_char"] == pytest.approx(2.449, abs=0.002)
    assert by["1", "prose"]["vs_same"] == pytest.approx(1.182, abs=0.002)
    assert by["2", "prose"]["vs_same"] == pytest.approx(0.475, abs=0.002)
    assert by["5 or later", "prose"]["vs_same"] == pytest.approx(0.287, abs=0.002)
    assert by["all", "verse"]["vs_same"] == pytest.approx(-0.110, abs=0.002)
    assert by["all", "prose"]["count"] == 422 and by["all", "prose"]["vs_same"] == pytest.approx(0.564, abs=0.002)
    # Prose lines that start in lowercase (or follow one closely) are the dear ones, clue in view or not.
    second = by["2", "prose"]
    assert second["clue_in_view"]["count"] == 88 and second["no_clue"]["count"] == 15
    assert second["clue_in_view"]["vs_same"] == pytest.approx(0.616, abs=0.002)
    assert second["no_clue"]["vs_same"] == pytest.approx(-0.356, abs=0.002)
    # The learned-position model shows the same shape, a little bigger.
    rows, _ = speech_line_rows(*line_end_scores(LEARNED, val_text), val_text)
    by = {(r["line"], r["speeches"]): r for r in rows}
    assert by["1", "prose"]["vs_same"] == pytest.approx(1.402, abs=0.002)
    assert by["2", "prose"]["vs_same"] == pytest.approx(0.695, abs=0.002)
    assert by["all", "prose"]["vs_same"] == pytest.approx(0.730, abs=0.002)
