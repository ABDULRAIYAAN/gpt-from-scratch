"""Tests for prepare_malay.py. Nothing here touches the network: fetch_page is replaced."""

import io
import json
import sys

import pytest

import prepare_malay
from prepare_malay import (PRINTABLE_ASCII, build_corpus, clean_article, clean_paragraph, fetch_page,
                           is_prose, page_offsets)

LONG = ("Kuala Lumpur ialah ibu negara Malaysia dan bandar yang paling ramai penduduk di negara itu, "
        "terletak di pertemuan Sungai Klang dan Sungai Gombak.")
LONG2 = ("Bandar ini bermula sebagai sebuah pekan perlombongan bijih timah pada tahun 1857 dan "
         "berkembang dengan pesat selepas itu.")

# Shaped like a real article from the dump: lead paragraph with a stripped template, a heading,
# a short line, a list, a paragraph in Jawi, then the end matter that must be cut.
ARTICLE = "\n".join([
    "Kuala Lumpur (, singkatan KL) ialah ibu negara Malaysia dan bandar yang paling ramai penduduk "
    "di negara itu, terletak di pertemuan Sungai Klang dan Sungai Gombak.",
    "",
    "Sejarah",
    LONG2,
    "Pendek sahaja.",
    " Senarai daerah di Selangor",
    "Nama dalam tulisan Jawi ialah كوال لمۏور dan nama ini "
    "digunakan sejak zaman dahulu lagi oleh penduduk tempatan.",
    "",
    "Rujukan",
    "Ini sepatutnya tidak muncul kerana ia datang selepas bahagian rujukan dalam rencana ini sahaja.",
])


def test_clean_article_keeps_only_the_prose_before_the_end_matter():
    out = clean_article(ARTICLE)
    assert out.split("\n") == [
        "Kuala Lumpur (singkatan KL) ialah ibu negara Malaysia dan bandar yang paling ramai penduduk "
        "di negara itu, terletak di pertemuan Sungai Klang dan Sungai Gombak.",
        LONG2,
    ]


@pytest.mark.parametrize("heading", sorted(prepare_malay.END_SECTIONS))
def test_every_end_section_stops_the_article(heading):
    assert clean_article(f"{LONG}\n{heading}\n{LONG2}") == LONG
    assert clean_article(f"{LONG}\n  {heading} \n{LONG2}") == LONG  # stray spaces around the heading


def test_a_heading_word_inside_a_sentence_does_not_stop_it():
    text = f"Rujukan utama untuk sejarah bandar ini ialah catatan pegawai British pada tahun 1880.\n{LONG}"
    assert clean_article(text).split("\n")[1] == LONG


def test_typographic_punctuation_becomes_ascii():
    text = ("Perang itu berlangsung dari 1941–1945 — empat tahun — dan disebut "
            "“Perang Pasifik” oleh ramai orang; suhu −5 darjah dicatatkan di situ.")
    out = clean_article(text)
    assert out == ('Perang itu berlangsung dari 1941-1945 - empat tahun - dan disebut '
                   '"Perang Pasifik" oleh ramai orang; suhu -5 darjah dicatatkan di situ.')


@pytest.mark.parametrize("raw, expected", [
    ("Air (, formula kimia: H2O) merupakan bahan.", "Air (formula kimia: H2O) merupakan bahan."),
    ("Air () merupakan bahan.", "Air merupakan bahan."),
    ("Air ( ; ) merupakan bahan.", "Air merupakan bahan."),
    ("Air  merupakan   bahan , kata dia .", "Air merupakan bahan, kata dia."),
    ("  Air merupakan bahan.  ", "Air merupakan bahan."),
])
def test_clean_paragraph(raw, expected):
    assert clean_paragraph(raw) == expected


def test_paragraph_rules():
    assert clean_article(LONG, min_paragraph_chars=len(LONG)) == LONG
    assert clean_article(LONG, min_paragraph_chars=len(LONG) + 1) == ""
    assert clean_article(LONG[:-1] + ",") == ""  # doesn't end a sentence: a list item or a caption
    assert clean_article(LONG[:-1] + "!") and clean_article(LONG[:-1] + "?")
    assert clean_article(LONG.replace("Malaysia", "Malaysía")) == ""  # one character outside ASCII


def test_clean_functions_reject_non_strings():
    for bad in (None, 123, ["line"]):
        with pytest.raises(TypeError, match="line must be str"):
            clean_paragraph(bad)
        with pytest.raises(TypeError, match="text must be str"):
            clean_article(bad)
        with pytest.raises(TypeError, match="paragraph must be str"):
            is_prose(bad, 80)


def test_clean_article_and_is_prose_reject_non_positive_min_chars():
    for bad in (0, -1, -50):
        with pytest.raises(ValueError, match="min_paragraph_chars must be positive"):
            clean_article(LONG, min_paragraph_chars=bad)
        with pytest.raises(ValueError, match="min_chars must be positive"):
            is_prose(LONG, min_chars=bad)


def test_output_uses_only_printable_ascii_and_cleaning_again_changes_nothing():
    noisy = "\n".join([ARTICLE.split("Rujukan")[0], "Café ² \t tab " + LONG, LONG2 + "  ", " " + LONG])
    out = clean_article(noisy)
    assert out and set(out) <= PRINTABLE_ASCII | {"\n"}
    assert "\n\n" not in out and not out.startswith("\n") and not out.endswith("\n")
    assert clean_article(out) == out


def test_page_offsets_are_spread_out_and_never_overlap():
    offs = page_offsets(64)
    assert offs[0] == 0 and len(offs) == 64
    gaps = [b - a for a, b in zip(offs, offs[1:])]
    assert min(gaps) >= prepare_malay.PAGE_SIZE and max(gaps) - min(gaps) <= 1
    assert offs[-1] + prepare_malay.PAGE_SIZE <= prepare_malay.NUM_ARTICLES
    assert page_offsets(3, num_rows=300, page_size=100) == [0, 100, 200]
    for bad in (0, -1, 3687):
        with pytest.raises(ValueError):
            page_offsets(bad)


def test_build_corpus_interleaves_pages_and_stops_at_an_article_boundary():
    pages = [["a1", "a2", "a3"], [], ["c1"], ["d1", "d2"]]
    assert build_corpus(pages, 10_000) == "a1\n\nc1\n\nd1\n\na2\n\nd2\n\na3\n"
    # "a1\n\nc1\n\nd1" is 10 characters; one more article needs 4 more
    assert build_corpus(pages, 10) == "a1\n\nc1\n\nd1\n"
    assert build_corpus(pages, 13) == "a1\n\nc1\n\nd1\n"
    assert build_corpus(pages, 14) == "a1\n\nc1\n\nd1\n\na2\n"
    # it stops at the first article that doesn't fit, even if a later, shorter one would
    assert build_corpus([["long article"], ["x"]], 5) == "\n"
    assert build_corpus([], 100) == "\n"


def test_build_corpus_never_goes_past_the_target():
    pages = [[f"p{p}a{i}" * (1 + (p * 7 + i * 3) % 11) for i in range(9)] for p in range(5)]
    for target in range(0, 600, 7):
        text = build_corpus(pages, target)
        assert len(text) - 1 <= target  # the trailing newline aside
        assert all(a in {x for page in pages for x in page} for a in text[:-1].split("\n\n") if a)


def test_build_corpus_rejects_negative_target():
    with pytest.raises(ValueError, match="target_chars must be non-negative"):
        build_corpus([["prose"]], -1)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_page_asks_for_the_right_rows_and_retries(monkeypatch):
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise OSError("connection reset")
        body = {"rows": [{"row_idx": 7, "row": {"title": "Air", "text": LONG}}]}
        return FakeResponse(json.dumps(body).encode())

    monkeypatch.setattr(prepare_malay.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(prepare_malay.time, "sleep", lambda s: None)
    assert fetch_page(5759) == [{"title": "Air", "text": LONG}]
    assert len(calls) == 2
    assert "config=20231101.ms" in calls[1] and "offset=5759" in calls[1] and "length=100" in calls[1]
    assert "dataset=wikimedia%2Fwikipedia" in calls[1] and "split=train" in calls[1]


def test_fetch_page_gives_up_after_the_last_retry(monkeypatch):
    def urlopen(url, timeout):
        raise OSError("blocked")

    monkeypatch.setattr(prepare_malay.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(prepare_malay.time, "sleep", lambda s: None)
    with pytest.raises(OSError):
        fetch_page(0, retries=2)


def fake_dump(offset, length=100):
    """Every page: one stub, one article with prose, one with only a list."""
    stub = {"title": "Embung", "text": "Embung merupakan sebuah kampung yang terletak di Nepal.\n\nRujukan\nNepal"}
    real = {"title": f"Rencana {offset}", "text": f"{LONG}\n\nSejarah\n{LONG2}\n\nLihat juga\n Senarai"}
    listing = {"title": "Senarai", "text": "Senarai\n A\n B\n C"}
    return [stub, real, listing]


def test_main_writes_a_file_train_py_can_use(monkeypatch, tmp_path, capsys):
    out = tmp_path / "malay.txt"
    monkeypatch.setattr(prepare_malay, "fetch_page", fake_dump)
    monkeypatch.setattr(sys, "argv", ["prepare_malay.py", "--out", str(out), "--pages", "4", "--chars", "820",
                                      "--min-article-chars", "200"])
    prepare_malay.main()
    text = out.read_text(encoding="utf-8")
    article = f"{LONG}\n{LONG2}"
    assert text == f"{article}\n\n{article}\n\n{article}\n"  # a 4th article would pass 820 characters
    assert "sha256" in capsys.readouterr().out

    from data import load_dataset, split_text
    from tokenizer import CharTokenizer
    train_text, val_text = split_text(load_dataset(str(out)))
    tok = CharTokenizer.from_text(train_text + val_text)
    assert tok.decode(tok.encode(val_text)) == val_text


def test_main_refuses_to_write_a_text_much_shorter_than_asked(monkeypatch, tmp_path):
    out = tmp_path / "malay.txt"
    monkeypatch.setattr(prepare_malay, "fetch_page", fake_dump)
    monkeypatch.setattr(sys, "argv", ["prepare_malay.py", "--out", str(out), "--pages", "2", "--chars", "100000",
                                      "--min-article-chars", "200"])
    with pytest.raises(SystemExit, match="larger --pages"):
        prepare_malay.main()
    assert not out.exists()


def test_main_rejects_non_positive_cli_arguments(monkeypatch, capsys):
    for flag, val in [("--chars", "0"), ("--chars", "-1"), ("--pages", "0"),
                      ("--min-article-chars", "0"), ("--min-paragraph-chars", "-10")]:
        monkeypatch.setattr(sys, "argv", ["prepare_malay.py", flag, val])
        with pytest.raises(SystemExit):
            prepare_malay.main()
        err = capsys.readouterr().err
        assert f"{flag} must be positive" in err
