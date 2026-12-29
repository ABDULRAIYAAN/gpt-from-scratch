"""
Build a Malay training text from Malay Wikipedia, about the size of Tiny Shakespeare.

The text comes from the Hugging Face copy of the Malay Wikipedia dump of 1 November 2023
(wikimedia/wikipedia, config "20231101.ms", 368,628 articles), read through the Hugging Face
datasets-server rows API with nothing but the standard library. Wikipedia text is licensed
CC BY-SA, so the file is built on your machine and is not committed (data/ is in .gitignore).

Wikipedia is not written like a play, and most of Malay Wikipedia is one-line stubs made by
bots ("X merupakan sebuah kampung yang terletak di Nepal."), so the raw articles need cleaning
before a small model can learn from them:

  1. Spread out: read --pages pages of 100 articles at evenly spaced offsets through the dump,
     so the text isn't all from the first (oldest) articles.
  2. Clean each article (clean_article): normalise Unicode, turn dashes and curly quotes into
     ASCII, stop at the first "Rujukan" / "Lihat juga" / "Pautan luar" section, remove empty
     brackets left behind by stripped templates, and keep only prose paragraphs: long enough,
     ending in . ! or ?, and written only in printable ASCII. Headings, lists, tables and
     paragraphs with Jawi, Thai or other scripts are dropped, which keeps the character
     vocabulary to under 100 characters.
  3. Drop stubs: an article needs at least --min-article-chars of prose left.
  4. Interleave (build_corpus): take the first article of every page, then the second of every
     page, and so on, until the next one would go past --chars. The validation split (the last
     10%) is then a mix of articles from right across the dump, like the training split.

Paragraphs are separated by one newline and articles by a blank line. The same arguments give
the same file every time (the dump snapshot is fixed); the SHA-256 is printed at the end.

Usage:
    python prepare_malay.py                                   # writes data/malay.txt
    python train.py --config small --data data/malay.txt --out checkpoints/malay
    python train.py --config small --data data/malay.txt --out checkpoints/malay_bpe --tokenizer bpe
    python evaluate.py --data data/malay.txt checkpoints/malay/ckpt.pt checkpoints/malay_bpe/ckpt.pt
"""

import argparse
import hashlib
import json
import os
import re
import time
import unicodedata
import urllib.parse
import urllib.request

ROWS_API = "https://datasets-server.huggingface.co/rows"
DATASET = "wikimedia/wikipedia"
CONFIG = "20231101.ms"
NUM_ARTICLES = 368_628  # rows in that config's train split
PAGE_SIZE = 100  # the most rows the API returns per request
TINY_SHAKESPEARE_CHARS = 1_115_394
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "malay.txt")

# Section headings that start the end matter of a Malay Wikipedia article (references, see
# also, external links, further reading, notes, sources, bibliography, gallery). Everything
# from the first one onwards is lists and links, not prose.
END_SECTIONS = {
    "Rujukan", "Lihat juga", "Pautan luar", "Bacaan lanjut", "Nota", "Nota kaki",
    "Sumber", "Bibliografi", "Galeri",
}

# Typographic punctuation -> plain ASCII, so "-" and "–" aren't two different tokens.
ASCII_PUNCT = str.maketrans({
    "–": "-", "—": "-", "−": "-",  # en dash, em dash, minus sign
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "\t": " ",
})
PRINTABLE_ASCII = frozenset(chr(i) for i in range(32, 127))

EMPTY_BRACKETS = re.compile(r"\(\s*[,;:]?\s*\)")  # "Air (, formula ...)" leaves "( )" or "(,)"
LEADING_COMMA = re.compile(r"\(\s*[,;:]\s*")  # "(, formula kimia: H2O)" -> "(formula kimia: H2O)"
SPACE_BEFORE_PUNCT = re.compile(r" +([,.;:!?])")


def clean_paragraph(line: str) -> str:
    """Tidy one line: one space between words, no empty brackets, no space before punctuation."""
    if not isinstance(line, str):
        raise TypeError(f"line must be str, got {type(line).__name__}")
    s = " ".join(line.split())
    s = EMPTY_BRACKETS.sub("", s)
    s = LEADING_COMMA.sub("(", s)
    s = SPACE_BEFORE_PUNCT.sub(r"\1", s)
    return " ".join(s.split())


def is_prose(paragraph: str, min_chars: int) -> bool:
    """A paragraph worth keeping: a full sentence or more, in characters the vocabulary allows."""
    if not isinstance(paragraph, str):
        raise TypeError(f"paragraph must be str, got {type(paragraph).__name__}")
    if min_chars <= 0:
        raise ValueError(f"min_chars must be positive, got {min_chars}")
    return (len(paragraph) >= min_chars
            and paragraph[-1] in ".!?"
            and set(paragraph) <= PRINTABLE_ASCII)


def clean_article(text: str, min_paragraph_chars: int = 80) -> str:
    """The prose of one article, one paragraph per line ("" if nothing is left)."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if min_paragraph_chars <= 0:
        raise ValueError(f"min_paragraph_chars must be positive, got {min_paragraph_chars}")
    text = unicodedata.normalize("NFKC", text).translate(ASCII_PUNCT)  # NFKC: no-break space -> space, ² -> 2
    kept = []
    for line in text.split("\n"):
        if " ".join(line.split()) in END_SECTIONS:
            break
        p = clean_paragraph(line)
        if is_prose(p, min_paragraph_chars):
            kept.append(p)
    return "\n".join(kept)


def page_offsets(n_pages: int, num_rows: int = NUM_ARTICLES, page_size: int = PAGE_SIZE) -> list[int]:
    """n_pages starting rows spread evenly through the dump, never overlapping or running off the end."""
    if n_pages < 1 or n_pages * page_size > num_rows:
        raise ValueError(f"need 1 to {num_rows // page_size} pages of {page_size}, got {n_pages}")
    return [i * num_rows // n_pages for i in range(n_pages)]


def fetch_page(offset: int, length: int = PAGE_SIZE, retries: int = 3) -> list[dict]:
    """Articles offset .. offset+length-1 of the dump, as dicts with "title" and "text"."""
    query = urllib.parse.urlencode(
        {"dataset": DATASET, "config": CONFIG, "split": "train", "offset": offset, "length": length})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{ROWS_API}?{query}", timeout=60) as r:
                return [row["row"] for row in json.load(r)["rows"]]
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def build_corpus(pages: list[list[str]], target_chars: int) -> str:
    """Interleave the pages' cleaned articles (first of each page, then second, ...) up to target_chars.

    Stops before the first article that would take the text past target_chars, so the result is
    at most target_chars long and never ends part-way through an article.
    """
    if target_chars < 0:
        raise ValueError(f"target_chars must be non-negative, got {target_chars}")
    order = [page[i] for i in range(max(map(len, pages), default=0)) for page in pages if i < len(page)]
    picked, total = [], 0
    for article in order:
        extra = len(article) + (2 if picked else 0)  # the blank line between articles
        if total + extra > target_chars:
            break
        picked.append(article)
        total += extra
    return "\n\n".join(picked) + "\n"


def main():
    p = argparse.ArgumentParser(description="Build a Malay training text from Malay Wikipedia.")
    p.add_argument("--out", default=DEFAULT_OUT, help="where to write the text")
    p.add_argument("--chars", type=int, default=TINY_SHAKESPEARE_CHARS,
                   help="target length in characters (default: the length of Tiny Shakespeare)")
    p.add_argument("--pages", type=int, default=64, help="pages of 100 articles to read, spread through the dump")
    p.add_argument("--min-article-chars", type=int, default=500,
                   help="drop articles with less prose than this after cleaning (mostly bot-made stubs)")
    p.add_argument("--min-paragraph-chars", type=int, default=80, help="drop shorter paragraphs")
    args = p.parse_args()

    if args.chars <= 0:
        p.error(f"--chars must be positive, got {args.chars}")
    if args.pages <= 0:
        p.error(f"--pages must be positive, got {args.pages}")
    if args.min_article_chars <= 0:
        p.error(f"--min-article-chars must be positive, got {args.min_article_chars}")
    if args.min_paragraph_chars <= 0:
        p.error(f"--min-paragraph-chars must be positive, got {args.min_paragraph_chars}")

    pages, n_read, n_kept = [], 0, 0
    for i, offset in enumerate(page_offsets(args.pages)):
        rows = fetch_page(offset)
        cleaned = [clean_article(r["text"], args.min_paragraph_chars) for r in rows]
        cleaned = [a for a in cleaned if len(a) >= args.min_article_chars]
        pages.append(cleaned)
        n_read, n_kept = n_read + len(rows), n_kept + len(cleaned)
        print(f"\rpage {i + 1}/{args.pages} (rows {offset:,}-{offset + len(rows) - 1:,}): "
              f"kept {n_kept:,} of {n_read:,} articles", end="", flush=True)
    print()

    text = build_corpus(pages, args.chars)
    n_articles = text.count("\n\n") + 1
    if len(text) < 0.9 * args.chars:
        raise SystemExit(f"only {len(text):,} characters of prose in {args.pages} pages; "
                         f"pass a larger --pages for {args.chars:,}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {args.out}: {len(text):,} characters, {n_articles:,} articles, "
          f"{len(set(text))} distinct characters")
    print(f"sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
