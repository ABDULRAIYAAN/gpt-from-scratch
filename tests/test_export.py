"""Check the wording export_web.py puts into the demo page, for each tokenizer and language."""

import html
import json
import os
import re
import sys

import pytest
import torch

import export_web
from export_web import LEARNED_CKPT, LEARNED_TRAINING, fill_template, page_text, training_summary
from model import GPT, GPTConfig
from tokenizer import BPETokenizer, load_tokenizer
from wording import PAGES, chip_buttons, malay_training, trim_play, trim_prose

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = open(os.path.join(ROOT, "web", "template.html"), encoding="utf-8").read()

TEXT = ("ROMEO:\nBut, soft! what light through yonder window breaks?\n"
        "It is the east, and Juliet is the sun.\n\n") * 4


def learned():
    ckpt = torch.load(LEARNED_CKPT, map_location="cpu")
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model, load_tokenizer(ckpt), ckpt


def bpe_model():
    tok = BPETokenizer.train(TEXT, vocab_size=300)
    config = GPTConfig(vocab_size=tok.vocab_size, block_size=64, n_embd=16, n_head=2, n_layer=3, dropout=0.0)
    ckpt = {"step": 5000, "val_loss": 2.8381, "max_iters": 5000, "minutes": 11.4, "hardware": "2-core CPU",
            "history": [{"step": 5000}]}
    return GPT(config), tok, ckpt


STATS = {"chars_per_token": 1.88, "bits_per_char": 2.1771}


@pytest.mark.parametrize("page", PAGES)
def test_every_placeholder_is_filled(page):
    """page_text() fills exactly the placeholders the template has, for both tokenizers and every page."""
    in_template = set(re.findall(r"\{\{(\w+)\}\}", TEMPLATE))
    model, tok, ckpt = learned()
    assert set(page_text(model, tok.state(), ckpt, LEARNED_TRAINING, None, page)) == in_template
    model, tok, ckpt = bpe_model()
    for stats in (STATS, None):
        page_html = fill_template(TEMPLATE, page_text(model, tok.state(), ckpt, training_summary(ckpt), stats, page))
        assert "{{" not in page_html


def test_character_page_keeps_its_wording():
    """The learned-position model's page (docs/learned.html, the old main page) says exactly what it always did."""
    model, tok, ckpt = learned()
    page = fill_template(TEMPLATE, page_text(model, tok.state(), ckpt, LEARNED_TRAINING, None))
    for text in [
        "one character at a time. Watch which letters it is weighing up",
        '<button type="button" id="one">Next letter</button>',
        "The 64 characters it can see. Brighter means it paid more attention to that character "
        "for this guess, averaged over all 16 attention heads.",
        "about 214,000 times smaller than GPT-3",
        "or remember more than 64 characters.",
        "<strong>Only knows 65 characters:</strong> most digits, symbols like @ # + / and emoji are dropped.",
        "Each step, the model looks at the last 64 characters and scores all 65 characters it knows.",
        "Inside, four Transformer blocks let every character attend to the characters before it.",
        "<dt>Parameters</dt><dd>816,705</dd>",
        "<dt>Context</dt><dd>64 characters</dd>",
        "<dt>Training</dt><dd>5,000 steps, 10 min, 2-core CPU</dd>",
        "<dt>Validation loss</dt><dd>1.60 (bigram 2.49)</dd>",
        "<main>",
        '<html lang="en">',
        "<title>Tiny Shakespeare GPT</title>",
        '<textarea id="prompt" spellcheck="false">ROMEO:\n</textarea>',
        '<button type="button" class="chip" data-prompt="First Citizen:&#10;Before we proceed any further, '
        'hear me speak.&#10;&#10;All:&#10;">First Citizen:</button>',
        '<span id="sheet-title">Sample from this model, opening ROMEO:</span>',
        "<li><strong>Can:</strong> keep the format of a play, invent speakers, spell most words, keep the rhythm of verse.</li>",
        'Try "Ask a question" to see.',
        "<dt>Saved at</dt><dd id=\"ckpt-step\">step 4,500</dd>",
        "Built by following Andrej Karpathy's YouTube lecture",
    ]:
        assert text in page, text
    body = page.split("<body>")[1].split("<script")[0]
    assert "token" not in body.lower()


def test_bpe_page_talks_about_tokens():
    model, tok, ckpt = bpe_model()
    page = fill_template(TEMPLATE, page_text(model, tok.state(), ckpt, training_summary(ckpt), STATS))
    for text in [
        '<main class="tokens">',
        '<button type="button" id="one">Next token</button>',
        "The model\u2019s top guesses for the next token",
        "The 64 tokens it can see, about 120 characters. Brighter means it paid more attention "
        "to that token for this guess, averaged over all 6 attention heads.",
        "or remember more than 64 tokens (about 120 characters).",
        f"scores all 300 tokens it knows: the 256 possible bytes, plus {len(tok.merges)} pieces",
        "Inside, three Transformer blocks let every token attend to the tokens before it.",
        "<dt>Context</dt><dd>64 tokens, ~120 characters</dd>",
        "<dt>Vocabulary</dt><dd>300 tokens</dd>",
        "<dt>Training</dt><dd>5,000 steps, 11 min, 2-core CPU</dd>",
        "<dt>Validation loss</dt><dd>2.84 per token</dd>",
        "<dt>Bits per character</dt><dd>2.18 (characters 2.33)</dd>",
    ]:
        assert text in page, text
    # nothing left over from the character model's wording
    html = page.split("<body>")[1].split("<script")[0]
    for old in ["Next letter", "next character", "65 characters", "bigram", "every character attend"]:
        assert old not in html, old


def test_bpe_page_without_the_dataset():
    """With no validation stats, the page leaves out the numbers that need them."""
    model, tok, ckpt = bpe_model()
    page = fill_template(TEMPLATE, page_text(model, tok.state(), ckpt, training_summary(ckpt), None))
    assert "The 64 tokens it can see. Brighter" in page
    assert "<dt>Context</dt><dd>64 tokens</dd>" in page
    assert "Bits per character" not in page and "about None" not in page


def test_training_summary():
    ckpt = {"step": 5000, "max_iters": 5000, "minutes": 11.4, "hardware": "2-core CPU"}
    assert training_summary(ckpt) == "5,000 steps, 11 min, 2-core CPU"
    # saved before the last step: the minutes don't cover the whole run, so leave them out
    assert training_summary(dict(ckpt, step=4500)) == "5,000 steps, 2-core CPU"
    # older checkpoints: total steps from the history, nothing else known
    assert training_summary({"step": 4500, "history": [{"step": 0}, {"step": 4500}]}) == "4,500 steps"


# ---------------------------------------------------------------- pages in other languages

def visible_text(page_html: str) -> str:
    """The words a visitor reads: the body without its scripts and tags."""
    body = page_html.split("<body>")[1].split("<script")[0]
    return html.unescape(re.sub(r"<[^>]+>", " ", body))


def ui_strings(page_html: str) -> dict:
    return json.loads(re.search(r"const UI = (\{.*?\});", page_html).group(1))


def test_every_page_gives_the_script_every_string():
    """Each page fills in the same UI strings, and every UI.name the script reads is one of them."""
    used = set(re.findall(r"UI\.(\w+)", TEMPLATE))
    model, tok, ckpt = bpe_model()
    keys = {name: set(ui_strings(fill_template(TEMPLATE, page_text(model, tok.state(), ckpt, "x", STATS, name))))
            for name in PAGES}
    assert keys["malay"] == keys["shakespeare"]
    assert used <= keys["shakespeare"], used - keys["shakespeare"]
    assert "{n}" in ui_strings(fill_template(TEMPLATE, page_text(model, tok.state(), ckpt, "x", STATS, "malay")))["done"]


def test_malay_page_is_in_malay():
    model, tok, ckpt = bpe_model()
    page = fill_template(TEMPLATE, page_text(model, tok.state(), ckpt, training_summary(ckpt), STATS, "malay"))
    for text in [
        '<html lang="ms">',
        "<title>GPT Melayu Kecil</title>",
        '<textarea id="prompt" spellcheck="false">Kuala Lumpur ialah</textarea>',
        '<button type="button" id="write">' not in page and '<button type="submit" class="write" id="write">Tulis rencana</button>',
        '<button type="button" id="one">Token seterusnya</button>',
        "64 token yang dapat dilihatnya, kira-kira 120 aksara.",
        "dipuratakan merentas kesemua 6 kepala perhatian.",
        "atau mengingat lebih daripada 64 token (kira-kira 120 aksara).",
        f"kesemua 300 token yang dikenalinya: 256 bait yang mungkin, serta {len(tok.merges)} cebisan",
        "Di dalamnya, tiga blok Transformer membolehkan setiap token",
        "<dt>Konteks</dt><dd>64 token, ~120 aksara</dd>",
        "<dt>Latihan</dt><dd>5,000 langkah, 11 min, CPU 2 teras</dd>",
        "<dt>Loss pengesahan</dt><dd>2.84 setiap token</dd>",
        "<dt>Bit setiap aksara</dt><dd>2.18 (model aksara 2.24)</dd>",
        '<dt>Disimpan pada</dt><dd id="ckpt-step">langkah 5,000</dd>',
        '<a href="https://ms.wikipedia.org/">Wikipedia Bahasa Melayu</a>',
    ]:
        assert text is True or text in page, text
    # no English left where a visitor can read it, and none in what the script shows
    words = visible_text(page)
    for english in ["Shakespeare", "scene", "Write", "Next", "character", "Opening", "Speed", "Length",
                    "Temperature", "Loading", "guesses", "Saved", " the ", "step", "Can:", "Built"]:
        assert english not in words, english
    ui = ui_strings(page)
    shakespeare_ui = ui_strings(fill_template(TEMPLATE, page_text(model, tok.state(), ckpt, "x", STATS)))
    for key, value in ui.items():
        if isinstance(value, str) and key not in ("tab",):
            assert value != shakespeare_ui[key], key
    assert ui["speakers"] is False and shakespeare_ui["speakers"] is True


def test_malay_character_page():
    """A Malay character model gets character wording, and no Shakespeare bigram comparison."""
    model, tok, ckpt = learned()
    page = fill_template(TEMPLATE, page_text(model, tok.state(), ckpt, LEARNED_TRAINING, None, "malay"))
    assert '<button type="button" id="one">Huruf seterusnya</button>' in page
    assert "<strong>Hanya mengenali 65 aksara:</strong>" in page
    assert "<dt>Loss pengesahan</dt><dd>1.60</dd>" in page and "bigram" not in page
    assert "<main>" in page and "token" not in visible_text(page).lower()


def test_prompt_is_escaped_and_named_in_the_sheet_title():
    model, tok, ckpt = bpe_model()
    page = fill_template(TEMPLATE, page_text(model, tok.state(), ckpt, "x", STATS, "malay", "A <b> & \"c\"\n"))
    assert '<textarea id="prompt" spellcheck="false">A &lt;b&gt; &amp; "c"\n</textarea>' in page
    assert "bermula dengan A &lt;b&gt; &amp; &quot;c&quot;</span>" in page


def test_chip_buttons():
    assert chip_buttons([("Q", 'say "hi" & <go>\n')]) == (
        '          <button type="button" class="chip" data-prompt="say &quot;hi&quot; &amp; &lt;go&gt;&#10;">Q</button>')
    model, tok, ckpt = bpe_model()
    page = fill_template(TEMPLATE, page_text(model, tok.state(), ckpt, "x", STATS, "malay"))
    prompts = [html.unescape(p) for p in re.findall(r'class="chip" data-prompt="([^"]*)"', page)]
    assert prompts[0] == "Kuala Lumpur ialah" and prompts[-1] == ""
    # every Malay opening is plain ASCII, the only characters the Malay models saw in training,
    # and none ends in a space, which a BPE model would read as the start of a word
    assert all(p.isascii() and not p.endswith(" ") for p in prompts)
    assert not PAGES["malay"].prompt.endswith(" ")


def test_malay_training_summary():
    assert malay_training("5,000 steps, 17 min, 2-core CPU") == "5,000 langkah, 17 min, CPU 2 teras"
    assert malay_training("4,500 steps") == "4,500 langkah"
    assert malay_training("3 h on a T4") == "3 h on a T4"


def test_trim_sample():
    # plays end on a complete speech, as before
    assert trim_play("A:\nHi.\n\nB:\nYo") == "A:\nHi."
    assert trim_play("no break") == "no break"
    # prose ends on a complete sentence, never inside a number
    assert trim_prose("Ia 3.5 meter. Kemudian sungai itu mengalir ke 2.") == "Ia 3.5 meter. Kemudian sungai itu mengalir ke 2."
    assert trim_prose("Ia 3.5 meter. Kemudian sungai itu 4.2") == "Ia 3.5 meter."
    assert trim_prose("Satu? Dua!\nTiga di") == "Satu? Dua!"
    # and stops at the end of the first article, rather than run into the next one
    assert trim_prose("Rencana satu. Tamat.\n\nRencana dua bermula. Lagi.") == "Rencana satu. Tamat."
    assert trim_prose("tiada tanda") == "tiada tanda"


def test_export_writes_a_malay_page(tmp_path, monkeypatch):
    """End to end: a small BPE checkpoint and a Malay text give a Malay page with a sample
    that ends on a full sentence and the bits per character of that text."""
    text = ("Kuala Lumpur ialah ibu negara Malaysia. Bandar ini terletak di tengah Semenanjung. "
            "Sungai Klang mengalir melalui bandar itu.\n") * 40
    data = tmp_path / "malay.txt"
    data.write_text(text, encoding="utf-8")
    tok = BPETokenizer.train(text, vocab_size=280)
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=tok.vocab_size, block_size=32, n_embd=16, n_head=2, n_layer=2, dropout=0.0)
    model = GPT(config)
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict(), "model_config": vars(config), "tokenizer": tok.state(),
                "step": 300, "val_loss": 3.1, "max_iters": 300, "minutes": 0.2, "hardware": "2-core CPU"},
               ckpt_path)
    out = tmp_path / "malay.html"
    seen = []
    monkeypatch.setattr(PAGES["malay"], "trim_sample", lambda t: seen.append(t) or "Dipotong di sini.")
    monkeypatch.setattr(sys, "argv", ["export_web.py", "--page", "malay", "--ckpt", str(ckpt_path),
                                      "--out", str(out), "--data", str(data)])
    export_web.main()
    page = out.read_text(encoding="utf-8")
    assert '<html lang="ms">' in page and "Bit setiap aksara" in page
    assert "<dt>Latihan</dt><dd>300 langkah, 0 min, CPU 2 teras</dd>" in page
    sample = json.loads(re.search(r'<script type="application/json" id="sample">(.*?)</script>', page).group(1))
    assert sample["prompt"] == "Kuala Lumpur ialah"
    # the page's own trimming is what decides where the sample ends
    assert len(seen) == 1 and sample["text"] == "Dipotong di sini."


def test_published_malay_page_is_current():
    """docs/malay.html carries today's engine, tokenizers and page script (its checkpoint
    isn't in git, so this is checked on the built page instead of by rebuilding it)."""
    page = open(os.path.join(ROOT, "docs", "malay.html"), encoding="utf-8").read()
    for name in ("engine.js", "tokenizer.js"):
        assert open(os.path.join(ROOT, "web", name), encoding="utf-8").read() in page, name
    script = TEMPLATE.split("const UI = {{ui}};")[1]
    assert "{{" not in script and script in page
    assert '<html lang="ms">' in page and ui_strings(page)["speakers"] is False
    weights = json.loads(re.search(r'<script type="application/json" id="weights">(.*?)</script>', page).group(1))
    assert weights["tokenizer"]["type"] == "bpe" and weights["config"]["vocab_size"] == 512
    sample = json.loads(re.search(r'<script type="application/json" id="sample">(.*?)</script>', page).group(1))
    assert sample["prompt"] == PAGES["malay"].prompt and sample["text"] == trim_prose(sample["text"])
