import os
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from data import DEFAULT_PATH, split_text
from evaluate import (LINE_ENDS, SYLLABLE_TABLES, count_syllables, count_words, line_feature_rows, load_checkpoint,
                      loss_by_syllables, newline_kinds, per_target_nll, prose_speeches, word_syllables)
from model import GPT, GPTConfig
from tokenizer import BPETokenizer, CharTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROPE = os.path.join(ROOT, "checkpoints", "rope.pt")

# A few speeches in Tiny Shakespeare's layout, with lines of verse of different lengths.
PLAY = ("BAPTISTA:\nGood morrow, neighbour Gremio.\nGod save you, gentlemen!\n\n"
        "PETRUCHIO:\nAnd you, good sir! Pray, have you not a daughter\nCall'd Katharina, fair and virtuous?\n\n"
        "BAPTISTA:\nI have a daughter, sir, called Katharina.\nYou are too blunt: go to it orderly.\n\n"
        "GREMIO:\nYou wrong me, Signior Gremio: give me leave.\nI have.\n\n")

# Words counted by hand, the way a modern reader says them.
HAND_COUNTED = {
    "the": 1, "fire": 1, "time": 1, "loved": 1, "walked": 1, "wanted": 2, "rises": 2, "hopes": 1, "little": 2,
    "table": 2, "people": 2, "beautiful": 3, "noble": 2, "cruel": 2, "power": 2, "heaven": 2, "quiet": 2,
    "being": 2, "doing": 2, "morrow": 2, "gentlemen": 3, "Gremio": 3, "Romeo": 3, "Mantua": 3, "Katharina": 4,
    "nation": 2, "glorious": 3, "troubled": 2, "troubles": 2, "called": 1, "eyes": 1, "goes": 1, "does": 1,
    "judges": 2, "thee": 1, "eye": 1, "while": 1, "whole": 1, "true": 1, "Juliet": 3, "Bianca": 3,
    "Christian": 2, "language": 2, "king": 1, "thing": 1, "saying": 2, "agreed": 2, "died": 1, "fortune": 2,
    "sorrow": 2, "daughter": 2, "affability": 5, "bashful": 2, "modesty": 3, "tongue": 1, "service": 2,
    "welcome": 2, "neighbour": 2, "Baptista": 3, "thousand": 2, "virtuous": 3, "orderly": 3, "Petruchio": 4,
    "Lucentio": 4, "Tranio": 3, "Hortensio": 4, "lord": 1, "majesty": 3, "Richard": 2, "Edward": 2,
    "England": 2, "crown": 1, "prithee": 2, "honour": 2, "villain": 2, "every": 3, "devil": 2, "even": 2,
    "over": 2, "never": 2, "sweet": 1, "death": 1, "breathe": 1, "alone": 2, "voice": 1, "maiden": 2,
    "unto": 2, "against": 2, "upon": 2, "whither": 2, "though": 1, "through": 1, "enough": 2, "house": 1,
    "lovely": 2, "privately": 3, "hopeful": 2, "special": 2, "partial": 2, "lov'd": 1, "o'er": 1, "banish'd": 2,
}
# Words the heuristic is known to get wrong: compounds and odd spellings.
KNOWN_MISSES = {"wherefore": (3, 2), "business": (3, 2), "sovereign": (3, 2), "something": (3, 2)}


def tiny_char_model(text, seed=0, block_size=8):
    tok = CharTokenizer.from_text(text)
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=block_size, n_embd=16, n_head=2, n_layer=2, dropout=0.0)
    return GPT(cfg).eval(), tok


def line_ends(text):
    """(target index, line) for every newline that ends a line of a speech."""
    kinds, prev = newline_kinds(text)
    return [(i - 1, text[int(prev[i]) + 1 : i]) for i in range(1, len(text))
            if int(kinds[i]) in LINE_ENDS]


def group_key(text, t, line):
    """What a line end is compared with: lines of its length that end the same way."""
    return len(line), int(newline_kinds(text)[0][t + 1])


def shared_count(keys):
    return sum(keys.count(k) > 1 for k in keys)


def full_view(text):
    """Context lengths where every target can see the whole text before it."""
    return torch.arange(1, len(text))


def test_word_syllables_match_hand_counts():
    wrong = {w: (word_syllables(w), n) for w, n in HAND_COUNTED.items() if word_syllables(w) != n}
    assert not wrong
    for w, (got, true) in KNOWN_MISSES.items():
        assert word_syllables(w) == got != true  # documented in the docstring; fixing one should update this
    assert word_syllables("Romeo") == word_syllables("ROMEO") == word_syllables("romeo")
    assert word_syllables("hmm") == 1  # every word has at least one syllable


def test_count_syllables_on_whole_lines():
    assert count_syllables("Now is the winter of our discontent") == 10
    assert count_syllables("But soft, what light through yonder window breaks?") == 10
    assert count_syllables("You are too blunt: go to it orderly.") == 10
    assert count_syllables("To be, or not to be: that is the question:") == 11  # a feminine ending
    assert count_syllables("Hic steterat Priami regia celsa senis.") == 14
    assert count_syllables("") == count_syllables(" ,.;:!?-") == 0
    # Apostrophes stay inside a word, hyphens split one.
    assert count_words("I'll visit her, full-gorged") == 5
    assert count_words("'Tis so, o'er the sea-sorrow") == 6
    assert count_syllables("lov'd") == 1 and count_syllables("loved") == 1


def test_residuals_are_zero_when_bits_only_depend_on_line_length_and_kind_of_end():
    text = PLAY * 3
    ends = line_ends(text)
    kinds, _ = newline_kinds(text)
    nll = torch.rand(len(text) - 1, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    for t, line in ends:
        # The newline's cost is set by its line length and by whether the speech ends there.
        nll[t] = 0.1 * len(line) - (1.0 if kinds[t + 1] == LINE_ENDS[1] else 0.0)
    for feature in ("syllables", "words"):
        rows, left_out = line_feature_rows(nll, full_view(text), text, feature)
        assert left_out == 0 and rows
        for r in rows:
            assert abs(r["vs_same_length"]) < 1e-12


def test_a_planted_syllable_effect_shows_up_at_fixed_length():
    # Two lines of the same length, one of 10 syllables and one of 8, so the effect can show.
    ten, eight = "And so to bed, my lord, and so to rest", "Go, get thee hence, and bring my horse"
    assert len(ten) == len(eight) and count_syllables(ten) == 10 and count_syllables(eight) == 8
    text = PLAY + f"KATHARINA:\n{ten}\n{eight}\nAy.\n\n" * 3  # both lines go on, so they're compared
    ends = line_ends(text)
    nll = torch.ones(len(text) - 1, dtype=torch.float64)
    # Lines of 10 syllables get cheaper newlines than other lines of the same length.
    for t, line in ends:
        nll[t] = 0.1 * len(line) - (0.5 if count_syllables(line) == 10 else 0.0)
    rows, _ = line_feature_rows(nll, full_view(text), text, "syllables", lo=7, hi=11)
    by = {r["syllables"]: r for r in rows}
    assert by["10"]["vs_same_length"] < -0.01   # cheaper than lines of the same length
    assert by["8"]["vs_same_length"] > 0.1      # the 8-syllable line is dearer than the 10 next to it
    assert all(r["vs_same_length"] >= -1e-12 for k, r in by.items() if k != "10")
    # Without the planted effect the same rows are all zero.
    for t, line in ends:
        nll[t] = 0.1 * len(line)
    rows, _ = line_feature_rows(nll, full_view(text), text, "syllables", lo=7, hi=11)
    assert all(abs(r["vs_same_length"]) < 1e-12 for r in rows)


def test_rows_cover_every_shared_line_end_and_residuals_sum_to_zero():
    text = PLAY * 2
    g = torch.Generator().manual_seed(1)
    nll = torch.rand(len(text) - 1, generator=g, dtype=torch.float64) * 3
    rows, left_out = line_feature_rows(nll, full_view(text), text, "syllables", lo=8, hi=11)
    ends = line_ends(text)
    keys = [group_key(text, t, line) for t, line in ends]
    assert left_out == 0
    assert sum(r["count"] for r in rows) == shared_count(keys)
    # Fixed-effect residuals add up to zero over every group, so over all the rows too.
    assert abs(sum(r["vs_same_length"] * r["count"] for r in rows)) < 1e-9
    # Each row's bits are the mean of its newlines' bits.
    bits = {t: nll[t].item() / torch.log(torch.tensor(2.0)).item() for t, _ in ends}
    ten = [bits[t] for (t, line), k in zip(ends, keys) if count_syllables(line) == 10 and keys.count(k) > 1]
    row = next(r for r in rows if r["syllables"] == "10")
    assert row["count"] == len(ten)
    assert row["bits_per_char"] == pytest.approx(sum(ten) / len(ten))
    labels = [r["syllables"] for r in rows]
    assert labels[0].endswith("or fewer") and labels[-1].endswith("or more")


def test_control_holds_the_other_count_fixed():
    text = PLAY * 3
    ends = line_ends(text)
    nll = torch.ones(len(text) - 1, dtype=torch.float64)
    for t, line in ends:
        nll[t] = 0.1 * len(line) + 0.3 * count_words(line)  # set by length and words, not syllables
    rows, _ = line_feature_rows(nll, full_view(text), text, "syllables", control="words")
    assert rows and all(abs(r["vs_same_length"]) < 1e-12 for r in rows)


# A prose speech: its second line starts in the middle of a sentence.
PROSE = ("GRUMIO:\nFirst, know, my horse is tired; my master and\nmistress fallen out.\n\n"
         "CURTIS:\nHow?\n\n")


def test_prose_speeches_marks_speeches_with_a_lowercase_line():
    text = PLAY + PROSE
    prose = prose_speeches(text)
    assert prose.shape == (len(text),) and prose.dtype == torch.bool
    start = text.index("GRUMIO:")
    end = text.index("\n\nCURTIS:") + 1                     # through the newline after "fallen out."
    assert prose[start:end].all()
    assert not prose[:start].any() and not prose[end:].any()  # the verse and the one-word speech stay verse
    assert not prose_speeches(PLAY).any()
    # A name line in lowercase doesn't make a speech prose; a first line after it does.
    assert not prose_speeches("lord:\nGood day.\n\n").any()
    assert prose_speeches("LORD:\ngood day.\n\n")[:-1].all()


def test_speeches_keeps_only_verse_or_prose_line_ends():
    text = (PLAY + PROSE) * 2
    nll = torch.rand(len(text) - 1, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    prose = prose_speeches(text)
    ends = line_ends(text)
    for speeches, want in (("verse", False), ("prose", True)):
        rows, left_out = line_feature_rows(nll, full_view(text), text, "syllables", speeches=speeches)
        keys = [group_key(text, t, line) for t, line in ends if bool(prose[t + 1]) == want]
        assert left_out == 0
        assert sum(r["count"] for r in rows) == shared_count(keys)
    everything, _ = line_feature_rows(nll, full_view(text), text, "syllables")
    assert sum(r["count"] for r in everything) == len(ends)  # every line repeats, so none is dropped
    with pytest.raises(ValueError, match="speeches"):
        line_feature_rows(nll, full_view(text), text, "syllables", speeches="songs")


def test_line_starts_out_of_view_are_left_out():
    text = PLAY * 2
    nll = torch.ones(len(text) - 1, dtype=torch.float64)
    context = torch.ones(len(text) - 1, dtype=torch.long)  # one character of context: no line start is in view
    rows, left_out = line_feature_rows(nll, context, text, "syllables")
    assert rows == [] and left_out == len(line_ends(text))


def test_bad_arguments_are_refused():
    text = PLAY
    nll, context = torch.ones(len(text) - 1, dtype=torch.float64), full_view(text)
    with pytest.raises(ValueError, match="must be one of"):
        line_feature_rows(nll, context, text, "stresses")
    with pytest.raises(ValueError, match="must be one of"):
        line_feature_rows(nll, context, text, "syllables", control="letters")
    with pytest.raises(ValueError, match="fixed"):
        line_feature_rows(nll, context, text, "words", control="words")
    with pytest.raises(ValueError, match="above"):
        line_feature_rows(nll, context, text, "syllables", lo=12, hi=9)
    with pytest.raises(ValueError, match="one value per character"):
        line_feature_rows(nll[:-1], context[:-1], text)


def test_loss_by_syllables_matches_per_target_nll():
    text = PLAY * 2
    model, tok = tiny_char_model(text, seed=3, block_size=16)
    model.train()
    tables, left_out = loss_by_syllables(model, tok, text, stride=1)
    assert model.training  # left as it was
    nll, context = per_target_nll(model, torch.tensor(tok.encode(text)), stride=1)
    assert [t for t, _, _ in tables] == [t for t, *_ in SYLLABLE_TABLES]
    for i, ((title, feature, rows), (_, f, control, speeches, lo, hi)) in enumerate(zip(tables, SYLLABLE_TABLES)):
        expected, expected_left_out = line_feature_rows(nll, context, text, f, lo, hi, control, speeches)
        assert feature == f and len(rows) == len(expected)
        for r, e in zip(rows, expected):
            assert r[feature] == e[feature] and r["count"] == e["count"]
            assert r["vs_same_length"] == pytest.approx(e["vs_same_length"], abs=1e-9)
        if i == 0:
            assert left_out == expected_left_out
    # With a 16-character window, the lines of 16 characters or more are out of view.
    assert left_out == sum(len(line) >= 16 for _, line in line_ends(text))


def test_loss_by_syllables_refuses_bpe():
    tok = BPETokenizer.train(PLAY * 3, 280)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=2, dropout=0.0))
    with pytest.raises(ValueError, match="character-level"):
        loss_by_syllables(model, tok, PLAY)


def test_by_syllables_on_the_command_line(tmp_path):
    text = PLAY * 12
    data = tmp_path / "play.txt"
    data.write_text(text, encoding="utf-8")
    _, val_text = split_text(text)
    model, tok = tiny_char_model(text, seed=7, block_size=64)
    path = tmp_path / "char.pt"
    torch.save({"model": model.state_dict(), "model_config": vars(model.config), "tokenizer": tok.state()}, path)
    cmd = [sys.executable, os.path.join(ROOT, "evaluate.py"), str(path), "--data", str(data), "--device", "cpu"]
    plain = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT).stdout
    assert "by the line's syllables" not in plain  # only when asked for
    out = subprocess.run(cmd + ["--by-syllables", "--stride", "1"], capture_output=True, text=True, check=True,
                         cwd=ROOT).stdout
    tables, left_out = loss_by_syllables(model, tok, val_text, stride=1)
    assert f"by the line's syllables and words (64-character window; {left_out:,} line ends left out" in out
    for title, feature, rows in tables:
        assert title[0].upper() + title[1:] in out
        for r in rows:
            assert (f"| {r[feature]} | {r['count']:,} | {r['line_length']:.1f} | {r['bits_per_char']:.3f} | "
                    f"{r['stderr']:.3f} | {r['vs_same_length']:+.3f} |") in out

    bpe = BPETokenizer.train(text, 280)
    torch.manual_seed(0)
    bpe_model = GPT(GPTConfig(vocab_size=bpe.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=2, dropout=0.0))
    bpe_path = tmp_path / "bpe.pt"
    torch.save({"model": bpe_model.state_dict(), "model_config": vars(bpe_model.config), "tokenizer": bpe.state()},
               bpe_path)
    for args in [[str(bpe_path), "--by-syllables"], [str(path), "--by-syllables", "--kv-cache"]]:
        res = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py"), *args, "--data", str(data),
                              "--device", "cpu"], capture_output=True, text=True, cwd=ROOT)
        assert res.returncode == 2 and "Traceback" not in res.stderr and "--by-syllables" in res.stderr


@pytest.mark.skipif(not os.path.exists(DEFAULT_PATH), reason="dataset not present")
def test_syllable_counts_of_the_validation_split_in_the_readme():
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        _, val_text = split_text(f.read())
    counts = [count_syllables(line) for _, line in line_ends(val_text)]
    assert len(counts) == 2597
    assert counts.count(10) == 966 and counts.count(11) == 579  # ten is by far the commonest count


@pytest.mark.skipif(not (os.path.exists(ROPE) and os.path.exists(DEFAULT_PATH)),
                    reason="trained checkpoint or dataset not present")
def test_syllable_numbers_in_the_readme():
    # The README's table is the --window 64 --stride 1 score. Scoring the whole split that way
    # takes minutes, but only the line ends matter here, and with stride 1 each one is predicted
    # from the (up to) 64 characters before it, so one forward pass per line end gives the same numbers.
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        _, val_text = split_text(f.read())
    model, tok = load_checkpoint(ROPE, "cpu")
    model.eval()                                                           # no dropout, as per_target_nll scores
    ids = torch.tensor(tok.encode(val_text))
    T = model.config.block_size
    nll = torch.zeros(len(ids) - 1, dtype=torch.float64)
    context = torch.clamp(torch.arange(1, len(ids)), max=T)  # (N-1,) what --window 64 --stride 1 gives
    targets = [t for t, _ in line_ends(val_text)]
    early = [t for t in targets if t + 1 < T]                              # too near the start for a full window
    targets = [t for t in targets if t + 1 >= T]
    with torch.no_grad():
        for t in early:                                                    # predicted from all t+1 ids before it
            logp = F.log_softmax(model(ids[None, : t + 1])[0][0, -1].float(), dim=-1)
            nll[t] = -logp[ids[t + 1]].double()
        for i in range(0, len(targets), 256):
            chunk = targets[i : i + 256]
            x = torch.stack([ids[t + 1 - T : t + 1] for t in chunk])       # (b, T)
            logp = F.log_softmax(model(x)[0][:, -1].float(), dim=-1)       # (b, vocab)
            nll[chunk] = -logp[torch.arange(len(chunk)), ids[[t + 1 for t in chunk]]].double()
    rows, left_out = line_feature_rows(nll, context, val_text, "syllables", 7, 13)
    by = {r["syllables"]: r for r in rows}
    assert left_out == 0
    assert by["10"]["count"] == 965 and by["13 or more"]["count"] == 148
    assert by["10"]["bits_per_char"] == pytest.approx(0.836, abs=0.002)
    assert by["10"]["vs_same_length"] == pytest.approx(-0.116, abs=0.002)
    assert by["13 or more"]["vs_same_length"] == pytest.approx(0.430, abs=0.002)
    controlled, _ = line_feature_rows(nll, context, val_text, "syllables", 7, 13, control="words")
    assert {r["syllables"]: r for r in controlled}["13 or more"]["vs_same_length"] == pytest.approx(0.372, abs=0.002)
    # In verse speeches alone, most of it goes away.
    verse, _ = line_feature_rows(nll, context, val_text, "syllables", 7, 13, speeches="verse")
    by = {r["syllables"]: r for r in verse}
    assert by["10"]["count"] == 872 and by["13 or more"]["count"] == 57
    assert by["10"]["vs_same_length"] == pytest.approx(-0.052, abs=0.002)
    assert by["13 or more"]["vs_same_length"] == pytest.approx(0.200, abs=0.002)
    prose, _ = line_feature_rows(nll, context, val_text, "syllables", 7, 13, speeches="prose")
    assert sum(r["count"] for r in prose) == 398
