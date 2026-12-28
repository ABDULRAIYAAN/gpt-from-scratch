"""
The words on the browser demo, one set per page.

export_web.py measures the model (context, vocabulary, bits per character, ...) and
passes those numbers here as a PageFacts; each page turns them into the text for the
{{placeholders}} in web/template.html, plus the strings the page's script shows (UI).

    shakespeare   English, for the Tiny Shakespeare models (docs/index.html, docs/bpe.html, docs/rope.html)
    malay         Bahasa Melayu, for the Malay Wikipedia models (docs/malay.html)

The English text is exactly what the page said before it had more than one language.
"""

import html
import json
import re
from dataclasses import dataclass

GPT3_PARAMS = 175e9

FOOTER_LINKS = {
    "me": '<a href="https://raiyaan-eight.vercel.app/">Abdul Raiyaan</a>',
    "lecture": '<a href="https://youtu.be/kCc8FmEb1nY">Let\'s build GPT</a>',
    "paper": '<a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>',
}
SOURCE = "https://github.com/ABDULRAIYAAN/gpt-from-scratch"


@dataclass
class PageFacts:
    """What export_web.py knows about the model, in plain numbers."""
    bpe: bool                    # byte-level BPE tokenizer, otherwise one token per character
    block_size: int              # T, the context window in tokens
    vocab_size: int              # V
    n_merges: int                # BPE merges (0 for characters)
    n_params: int
    n_layer: int
    n_head: int
    n_embd: int
    val_loss: float              # nats per token, as saved in the checkpoint
    step: int                    # the training step the checkpoint was saved at
    training: str                # "5,000 steps, 10 min, 2-core CPU"
    prompt: str                  # the opening the page starts with
    chars_per_token: float | None = None  # on the validation split (BPE only, when the text is there)
    bits_per_char: float | None = None
    rope: bool = False           # rotary position embeddings instead of a learned position table
    n_kv_head: int | None = None  # key/value heads with grouped-query attention, None for one per query head

    @property
    def approx_chars(self) -> int | None:
        """The context window in characters, for a BPE model whose validation split was read."""
        return round(self.block_size * self.chars_per_token) if self.bpe and self.chars_per_token else None

    @property
    def gpt3_ratio(self) -> str:
        return f"{round(GPT3_PARAMS / self.n_params, -3):,.0f}"


def chip_buttons(chips: list[tuple[str, str]]) -> str:
    """Example-opening buttons: (label, prompt) pairs, with newlines kept as &#10;."""
    def attr(s):
        return html.escape(s, quote=True).replace("\n", "&#10;")
    return "\n".join(f'          <button type="button" class="chip" data-prompt="{attr(p)}">{html.escape(l)}</button>'
                     for l, p in chips)


def spec_rows(rows: list[tuple[str, str]]) -> str:
    return "\n".join(f"        <dt>{k}</dt><dd>{v}</dd>" for k, v in rows)


def ui_json(ui: dict) -> str:
    """The page script's strings as a JS object literal (JSON, safe inside <script>)."""
    return json.dumps(ui, ensure_ascii=False).replace("</", "<\\/")


# ---------------------------------------------------------------- English, Shakespeare

SHAKESPEARE_CHIPS = [
    ("ROMEO:", "ROMEO:\n"),
    ("JULIET: O", "JULIET:\nO "),
    ("KING RICHARD III:", "KING RICHARD III:\n"),
    ("First Citizen:", "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\n"),
    ("Ask a question", "What is the capital of France?"),
    ("Blank page", ""),
]
SHAKESPEARE_BIGRAM_LOSS = 2.49    # bigram.py, nats per character
SHAKESPEARE_CHAR_BITS = 2.327     # character model, evaluate.py on the full validation split
ENGLISH_NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                   "eleven", "twelve"]


def shakespeare(f: PageFacts) -> dict:
    T, V = f.block_size, f.vocab_size
    unit = "token" if f.bpe else "character"
    about = f"about {f.approx_chars} characters" if f.approx_chars else None
    if f.bpe:
        lede = ("Give it the start of a scene and it writes the rest, one token at a time: "
                "a token is a common piece of text, such as “ the” or “ing”. "
                "Watch which tokens it is weighing up, and which earlier tokens it is paying "
                "attention to, or pick the next token yourself.")
        window = f"The {T} tokens it can see" + (f", {about}" if about else "") + "."
        memory = f"{T} tokens" + (f" ({about})" if about else "")
        vocab_note = ("<strong>Reads bytes:</strong> it can take in any text, emoji included, but "
                      "it only ever saw the characters in the plays, so it rarely writes anything else.")
        each_step = (f"Each step, the model looks at the last {T} tokens and scores all {V:,} tokens it knows: "
                     f"the 256 possible bytes, plus {f.n_merges} pieces such as “ the” that byte-pair "
                     f"encoding learned by merging the most common pairs in the plays.")
    else:
        lede = ("Give it the start of a scene and it writes the rest, one character at a time. "
                "Watch which letters it is weighing up, and which earlier characters it is paying "
                "attention to, or pick the next letter yourself.")
        window = f"The {T} characters it can see."
        memory = f"{T} characters"
        vocab_note = (f"<strong>Only knows {V} characters:</strong> most digits, symbols like @ # + / "
                      f"and emoji are dropped.")
        each_step = f"Each step, the model looks at the last {T} characters and scores all {V} characters it knows."

    specs = [
        ("Parameters", f"{f.n_params:,}"),
        ("Architecture", f"{f.n_layer} layers, {f.n_head} heads, {f.n_embd}-wide"
                         + (", rotary positions" if f.rope else "")
                         + (f", {f.n_kv_head} shared key/value head{'s' if f.n_kv_head > 1 else ''}"
                            if f.n_kv_head else "")),
        ("Context", f"{T} tokens, ~{f.approx_chars} characters" if f.approx_chars else f"{T} {unit}s"),
        ("Vocabulary", f"{V:,} {unit}s"),
        ("Training text", "1.1M characters"),
        ("Training", f.training),
    ]
    if f.bpe:
        specs.append(("Validation loss", f"{f.val_loss:.2f} per token"))
        if f.bits_per_char is not None:
            specs.append(("Bits per character", f"{f.bits_per_char:.2f} (characters {SHAKESPEARE_CHAR_BITS:.2f})"))
    else:
        specs.append(("Validation loss", f"{f.val_loss:.2f} (bigram {SHAKESPEARE_BIGRAM_LOSS:.2f})"))

    n_blocks = ENGLISH_NUMBERS[f.n_layer] if f.n_layer < len(ENGLISH_NUMBERS) else str(f.n_layer)
    cand_sub = f"The model’s top guesses for the next {unit}, at {{settings}}. Click one to choose it yourself."
    return {
        "lang": "en",
        "title": "Tiny Shakespeare GPT",
        "description": (f"A small GPT language model built from scratch in PyTorch and trained on Shakespeare's "
                        f"plays. It runs in your browser and shows its next-{unit} guesses and attention as it writes."),
        "og_description": ("A GPT built from scratch, running live in your browser. Watch what it guesses "
                           "and where it looks as it writes a Shakespeare scene."),
        "kicker": "A Transformer language model, built from scratch",
        "lede": lede + " The model runs on your device, so nothing you type leaves this page.",
        "prompt_label": "Opening lines",
        "chips_label": "Example openings",
        "chips": chip_buttons(SHAKESPEARE_CHIPS),
        "length_label": "Length",
        "chars": "characters",
        "speed_label": "Speed", "slow": "Slow", "normal": "Normal", "fast": "Fast",
        "temp_label": "Temperature",
        "temp_hint": "Drag it and watch the bars on the right. Low makes the top guess dominate; high spreads the odds.",
        "off": "off",
        "top_p_hint": ("Keeps only the likeliest guesses that together hold this share of the odds, and never "
                       "picks the rest. How many survive changes every step."),
        "write_button": "Write the scene",
        "next_button": "Next token" if f.bpe else "Next letter",
        "stop": "Stop", "copy": "Copy text", "start_over": "Start over",
        "sheet_label": "Generated script",
        "sheet_title": f"Sample from this model, opening {html.escape(f.prompt.strip())}",
        "loading": "Loading model",
        "notes_label": "What the model is doing",
        "cands_heading": "What comes next?",
        "cand_sub": cand_sub.replace("{settings}", "temperature 0.8"),
        "lens_heading": "Where it is looking",
        "lens_sub": (f"{window} Brighter means it paid more attention to that {unit} for this guess, "
                     f"averaged over all {f.n_layer * f.n_head} attention heads."),
        "less": "less", "more": "more",
        "chat_heading": "Is it like ChatGPT?",
        "chat_answer": (f"No. It uses the same core idea, a Transformer that predicts what comes next, but it is "
                        f"about {f.gpt3_ratio} times smaller than GPT-3 and only ever read Shakespeare. It was never "
                        f"taught to chat, so it treats a question as the start of a script. Try \"Ask a question\" to see."),
        "can": ("<strong>Can:</strong> keep the format of a play, invent speakers, spell most words, "
                "keep the rhythm of verse."),
        "cannot": ("<strong>Cannot:</strong> answer questions, follow instructions, write about a topic you "
                   f"choose, make sense across lines, or remember more than {memory}."),
        "vocab_note": vocab_note,
        "how_heading": "How it writes",
        "each_step": each_step + (" Softmax turns the scores into the probabilities in the bars, and it picks one "
                                  "at random in proportion to them."),
        "inside": (f"Inside, {n_blocks} Transformer blocks let every {unit} attend to the {unit}s before it. "
                   "The attention strip shows where it looked for the current guess. It has no idea what any "
                   "word means, so it writes things that sound right but rarely make sense."),
        "model_heading": "The model",
        "specs": spec_rows(specs),
        "saved_at": "Saved at",
        "saved_step": f"step {f.step:,}",
        "footer": (f"    <span>Built from scratch in PyTorch by {FOOTER_LINKS['me']} · "
                   f"<a href=\"{SOURCE}\">Source on GitHub</a></span>\n"
                   f"    <span>Built by following Andrej Karpathy's YouTube lecture {FOOTER_LINKS['lecture']}, "
                   f"based on {FOOTER_LINKS['paper']}</span>"),
        "ui": {
            "speakers": True,
            "newline": "newline", "space": "space", "tab": "tab",
            "temperature": "temperature",
            "cut": "cut", "choose": "Choose", "cutByTopP": "cut by top-p", "percent": "percent",
            "writtenNow": "Written just now,",
            "youChose": "You chose", "added": "Added",
            "leftOut": "Left out characters it never saw in training:",
            "chars": "characters", "off": "off",
            "candSub": cand_sub,
            "copied": "Copied to clipboard",
            "copyBlocked": "Copy was blocked. Select the text and copy it by hand.",
            "ready": "Ready",
            "stoppedAt": "Stopped at {n} characters",
            "writing": "Writing",
            "done": "{n} characters written",
            "step": "step",
            "modelReady": "Model ready",
            "loadFailed": "The model could not load. Reload the page to try again.",
        },
    }


def trim_play(text: str) -> str:
    """End the sample shown on load on a complete speech."""
    return text[: text.rindex("\n\n")] if "\n\n" in text else text


# ---------------------------------------------------------------- Bahasa Melayu, Wikipedia

# No opening ends in a space: BPE tokens carry their leading space (" sebuah"), so a
# trailing one leaves the model starting mid-word and its first guesses look random.
MALAY_CHIPS = [
    ("Kuala Lumpur", "Kuala Lumpur ialah"),
    ("Sejarah", "Pada abad ke-15,"),
    ("Tokoh", "Beliau dilahirkan di"),
    ("Sungai", "Sungai ini"),
    ("Tanya soalan", "Apakah ibu negara Perancis?"),
    ("Halaman kosong", ""),
]
MALAY_CHAR_BITS = 2.240           # Malay character model, results/malay_eval.txt
MALAY_NUMBERS = ["sifar", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "lapan", "sembilan",
                 "sepuluh", "sebelas", "dua belas"]


def malay_training(training: str) -> str:
    """'5,000 steps, 17 min, 2-core CPU' -> '5,000 langkah, 17 min, CPU 2 teras'."""
    training = re.sub(r"\bsteps\b", "langkah", training)
    return re.sub(r"\b(\d+)-core CPU\b", r"CPU \1 teras", training)


def malay(f: PageFacts) -> dict:
    T, V = f.block_size, f.vocab_size
    unit = "token" if f.bpe else "aksara"   # Malay nouns don't change in the plural
    about = f"kira-kira {f.approx_chars} aksara" if f.approx_chars else None
    if f.bpe:
        lede = ("Berikan permulaan sebuah rencana dan ia akan menulis selebihnya, satu token pada satu masa: "
                "token ialah cebisan teks yang kerap muncul, seperti “ meng” atau “kan”. "
                "Lihat token mana yang sedang ditimbangnya, dan token terdahulu mana yang diberi perhatian, "
                "atau pilih sendiri token seterusnya.")
        window = f"{T} token yang dapat dilihatnya" + (f", {about}" if about else "") + "."
        memory = f"{T} token" + (f" ({about})" if about else "")
        vocab_note = ("<strong>Membaca bait:</strong> ia boleh menerima apa-apa teks, termasuk emoji, tetapi "
                      "ia hanya pernah melihat huruf rumi tanpa aksen dalam rencana itu, jadi ia jarang menulis "
                      "yang lain.")
        each_step = (f"Pada setiap langkah, model melihat {T} token terakhir dan memberi markah kepada kesemua "
                     f"{V:,} token yang dikenalinya: 256 bait yang mungkin, serta {f.n_merges} cebisan seperti "
                     f"“kan” yang dipelajari oleh pengekodan pasangan bait (byte-pair encoding) dengan "
                     f"menggabungkan pasangan yang paling kerap muncul dalam rencana.")
    else:
        lede = ("Berikan permulaan sebuah rencana dan ia akan menulis selebihnya, satu aksara pada satu masa. "
                "Lihat huruf mana yang sedang ditimbangnya, dan aksara terdahulu mana yang diberi perhatian, "
                "atau pilih sendiri huruf seterusnya.")
        window = f"{T} aksara yang dapat dilihatnya."
        memory = f"{T} aksara"
        vocab_note = (f"<strong>Hanya mengenali {V} aksara:</strong> huruf beraksen, tulisan Jawi dan emoji "
                      f"akan dibuang.")
        each_step = (f"Pada setiap langkah, model melihat {T} aksara terakhir dan memberi markah kepada kesemua "
                     f"{V} aksara yang dikenalinya.")

    specs = [
        ("Parameter", f"{f.n_params:,}"),
        ("Seni bina", f"{f.n_layer} lapisan, {f.n_head} kepala, lebar {f.n_embd}"
                      + (", kedudukan berputar (RoPE)" if f.rope else "")
                      + (f", {f.n_kv_head} kepala kunci/nilai dikongsi" if f.n_kv_head else "")),
        ("Konteks", f"{T} token, ~{f.approx_chars} aksara" if f.approx_chars else f"{T} {unit}"),
        ("Kosa kata", f"{V:,} {unit}"),
        ("Teks latihan", "1.1 juta aksara"),
        ("Latihan", malay_training(f.training)),
    ]
    if f.bpe:
        specs.append(("Loss pengesahan", f"{f.val_loss:.2f} setiap token"))
        if f.bits_per_char is not None:
            specs.append(("Bit setiap aksara", f"{f.bits_per_char:.2f} (model aksara {MALAY_CHAR_BITS:.2f})"))
    else:
        specs.append(("Loss pengesahan", f"{f.val_loss:.2f}"))

    n_blocks = MALAY_NUMBERS[f.n_layer] if f.n_layer < len(MALAY_NUMBERS) else str(f.n_layer)
    cand_sub = f"Tekaan teratas model untuk {unit} seterusnya, pada {{settings}}. Klik satu untuk memilihnya sendiri."
    return {
        "lang": "ms",
        "title": "GPT Melayu Kecil",
        "description": (f"Model bahasa GPT kecil yang dibina dari awal dengan PyTorch dan dilatih pada Wikipedia "
                        f"Bahasa Melayu. Ia berjalan dalam pelayar anda dan menunjukkan tekaan {unit} seterusnya "
                        f"serta perhatiannya semasa menulis."),
        "og_description": ("GPT yang dibina dari awal, berjalan terus dalam pelayar anda. Lihat apa yang diteka "
                           "dan ke mana ia melihat semasa menulis rencana dalam Bahasa Melayu."),
        "kicker": "Model bahasa Transformer, dibina dari awal",
        "lede": lede + " Model ini berjalan pada peranti anda, jadi apa-apa yang anda taip tidak keluar dari halaman ini.",
        "prompt_label": "Ayat pembuka",
        "chips_label": "Contoh permulaan",
        "chips": chip_buttons(MALAY_CHIPS),
        "length_label": "Panjang",
        "chars": "aksara",
        "speed_label": "Kelajuan", "slow": "Perlahan", "normal": "Biasa", "fast": "Pantas",
        "temp_label": "Suhu",
        "temp_hint": ("Seret dan perhatikan bar di sebelah kanan. Nilai rendah membuatkan tekaan teratas "
                      "menguasai; nilai tinggi meratakan peluang."),
        "off": "tutup",
        "top_p_hint": ("Hanya menyimpan tekaan paling mungkin yang bersama-sama memegang bahagian peluang ini, "
                       "dan tidak sekali-kali memilih yang lain. Bilangan yang kekal berubah pada setiap langkah."),
        "write_button": "Tulis rencana",
        "next_button": "Token seterusnya" if f.bpe else "Huruf seterusnya",
        "stop": "Berhenti", "copy": "Salin teks", "start_over": "Mula semula",
        "sheet_label": "Teks yang dijana",
        "sheet_title": f"Sampel daripada model ini, bermula dengan {html.escape(f.prompt.strip())}",
        "loading": "Memuatkan model",
        "notes_label": "Apa yang sedang dilakukan model",
        "cands_heading": "Apa seterusnya?",
        "cand_sub": cand_sub.replace("{settings}", "suhu 0.8"),
        "lens_heading": "Ke mana ia melihat",
        "lens_sub": (f"{window} Lebih terang bermakna lebih banyak perhatian diberikan kepada {unit} itu untuk "
                     f"tekaan ini, dipuratakan merentas kesemua {f.n_layer * f.n_head} kepala perhatian."),
        "less": "kurang", "more": "lebih",
        "chat_heading": "Adakah ia seperti ChatGPT?",
        "chat_answer": (f"Tidak. Ia menggunakan idea teras yang sama, iaitu Transformer yang meramalkan apa yang "
                        f"datang seterusnya, tetapi ia kira-kira {f.gpt3_ratio} kali lebih kecil daripada GPT-3 dan "
                        f"hanya pernah membaca 401 rencana Wikipedia Bahasa Melayu. Ia tidak pernah diajar untuk "
                        f"berbual, jadi ia menganggap soalan sebagai permulaan sebuah rencana. Cuba "
                        f"“Tanya soalan” untuk melihatnya."),
        "can": ("<strong>Boleh:</strong> menulis ayat yang berbunyi seperti ensiklopedia, mengeja kebanyakan "
                "perkataan, menggunakan imbuhan seperti meN-, ber- dan -kan, serta mencipta nama tempat dan tokoh."),
        "cannot": ("<strong>Tidak boleh:</strong> menjawab soalan, mengikut arahan, menulis tentang topik pilihan "
                   f"anda, memberi fakta yang betul, masuk akal dari satu ayat ke ayat seterusnya, atau mengingat "
                   f"lebih daripada {memory}."),
        "vocab_note": vocab_note,
        "how_heading": "Bagaimana ia menulis",
        "each_step": each_step + (" Softmax menukar markah itu kepada kebarangkalian dalam bar, dan ia memilih satu "
                                  "secara rawak mengikut kadar kebarangkalian tersebut."),
        "inside": (f"Di dalamnya, {n_blocks} blok Transformer membolehkan setiap {unit} memberi perhatian kepada "
                   f"{unit} sebelumnya. Jalur perhatian menunjukkan ke mana ia melihat untuk tekaan semasa. Ia "
                   "langsung tidak tahu maksud mana-mana perkataan, jadi ia menulis ayat yang kedengaran betul "
                   "tetapi jarang masuk akal."),
        "model_heading": "Model",
        "specs": spec_rows(specs),
        "saved_at": "Disimpan pada",
        "saved_step": f"langkah {f.step:,}",
        "footer": (f"    <span>Dibina dari awal dengan PyTorch oleh {FOOTER_LINKS['me']} · "
                   f"<a href=\"{SOURCE}\">Kod sumber di GitHub</a> · Teks latihan daripada "
                   f"<a href=\"https://ms.wikipedia.org/\">Wikipedia Bahasa Melayu</a> "
                   f"(<a href=\"https://creativecommons.org/licenses/by-sa/4.0/\">CC BY-SA</a>)</span>\n"
                   f"    <span>Dibina dengan mengikuti kuliah YouTube Andrej Karpathy, {FOOTER_LINKS['lecture']}, "
                   f"berdasarkan {FOOTER_LINKS['paper']}</span>"),
        "ui": {
            "speakers": False,
            "newline": "baris baru", "space": "ruang", "tab": "tab",
            "temperature": "suhu",
            "cut": "buang", "choose": "Pilih", "cutByTopP": "dibuang oleh top-p", "percent": "peratus",
            "writtenNow": "Ditulis sebentar tadi,",
            "youChose": "Anda memilih", "added": "Ditambah",
            "leftOut": "Aksara yang tidak pernah dilihatnya semasa latihan dibuang:",
            "chars": "aksara", "off": "tutup",
            "candSub": cand_sub,
            "copied": "Disalin ke papan klip",
            "copyBlocked": "Salinan disekat. Pilih teks itu dan salin secara manual.",
            "ready": "Sedia",
            "stoppedAt": "Berhenti selepas {n} aksara",
            "writing": "Menulis",
            "done": "{n} aksara siap ditulis",
            "step": "langkah",
            "modelReady": "Model sedia",
            "loadFailed": "Model tidak dapat dimuatkan. Muat semula halaman untuk mencuba lagi.",
        },
    }


def trim_prose(text: str) -> str:
    """End the sample shown on load at the end of its first article (a blank line), on a
    complete sentence: after the last '.', '!' or '?' followed by whitespace or the end of
    the text (so not inside a number like 3.5)."""
    if "\n\n" in text:
        text = text[: text.index("\n\n")]
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", text)]
    return text[: ends[-1]] if ends else text


# ---------------------------------------------------------------- the pages

@dataclass
class Page:
    wording: callable            # PageFacts -> {placeholder: text, "ui": {...}}
    prompt: str                  # opening for the sample shown on load (and the textarea)
    data: str | None             # training text, for a BPE model's bits per character (None: data.py's default)
    trim_sample: callable        # cuts the sample shown on load to a natural end


PAGES = {
    "shakespeare": Page(shakespeare, "ROMEO:\n", None, trim_play),
    "malay": Page(malay, "Kuala Lumpur ialah", "data/malay.txt", trim_prose),
}


def fields(page: str, facts: PageFacts) -> dict:
    """Every template placeholder for this page, as text ready to drop into the HTML."""
    out = PAGES[page].wording(facts)
    out["ui"] = ui_json(out["ui"])
    out["prompt"] = html.escape(facts.prompt, quote=False)
    out["main_attr"] = ' class="tokens"' if facts.bpe else ""
    return out
