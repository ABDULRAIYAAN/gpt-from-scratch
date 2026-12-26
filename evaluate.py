"""
Evaluate checkpoints on the whole validation split and report bits per character.

Loss per token cannot be compared between tokenizers: a BPE token covers about two
characters, so guessing the next token is a harder job than guessing the next character,
and its loss is bigger even when the model is better. Bits per character puts every
tokenizer on the same scale: add up how surprised the model is by each token of the
validation text (its negative log-likelihood), convert from nats to bits, and divide by
the number of characters those tokens spell out.

Unlike the loss printed during training, which is an average over random batches, this
scores every token of the validation text exactly once, so the number is exact and the
same every time it is run.

Usage:
    python evaluate.py                                        # checkpoints/ckpt.pt
    python evaluate.py checkpoints/ckpt.pt checkpoints/bpe/ckpt.pt
    python evaluate.py --stride 32                            # overlapping windows: more context per token
    python evaluate.py --by-context                           # loss by how many tokens of context it had
    python evaluate.py --by-context chars ckpt.pt bpe/ckpt.pt # ... counted in characters, side by side
    python evaluate.py --window 32 --stride 1 a.pt b.pt       # the same 32 tokens of context for both
    python evaluate.py --kv-cache                             # score it the way cached generation reads text
    python evaluate.py --by-class ckpt.pt rope.pt             # bits per character by kind of character
    python evaluate.py ckpt.pt rope.pt --by-class --by-context # ... and by context length, crossed
    python evaluate.py rope.pt --by-newline --window 32 --stride 1  # newlines by kind and by line length
    python evaluate.py rope.pt --by-syllables --window 64 --stride 1  # line ends by syllables, length fixed
    python evaluate.py rope.pt --by-speech-line --window 64 --stride 1  # line ends by place in the speech
    python evaluate.py ckpt.pt rope.pt --swap-speaker         # first lines re-scored under other speakers' names
"""

import argparse
import math
import re

import torch
from torch.nn import functional as F

from bigram import count_table
from data import DEFAULT_PATH, load_dataset, pick_device, split_text
from model import GPT, GPTConfig, KVCache
from tokenizer import CharTokenizer, load_tokenizer


def check_window(window: int | None, block_size: int) -> int:
    """How many tokens the model may look at per prediction: block_size unless window is smaller.

    A model can read any window up to the block_size it was trained with (the position table
    has block_size rows), so window caps every evaluation function's T. Scoring two checkpoints
    with the same window and stride gives every target the same context in both, which is how
    models trained with different block sizes can be compared fairly.
    """
    window = block_size if window is None else window
    if not 1 <= window <= block_size:
        raise ValueError(f"window must be between 1 and the model's block_size ({block_size}), got {window}")
    return window


def check_stride(stride: int | None, T: int) -> int:
    stride = T if stride is None else stride
    if not 1 <= stride <= T:
        raise ValueError(f"stride must be between 1 and block_size ({T}), got {stride}")
    return stride


def score_windows(N: int, T: int, stride: int) -> list[tuple[int, int, int]]:
    """The windows total_nll runs over a sequence of N ids, as (begin, end, n_new).

    Window w reads ids[begin:end] and predicts ids[begin+1:end+1]; only its last n_new
    targets are new (the earlier ones were scored by the window before it).
    """
    windows, prev_end = [], 0
    for begin in range(0, N - 1, stride):
        end = min(begin + T, N - 1)
        windows.append((begin, end, end - prev_end))
        prev_end = end
        if end == N - 1:
            break
    return windows


@torch.no_grad()
def total_nll(model: GPT, ids: torch.Tensor, stride: int | None = None, batch_size: int = 64,
              window: int | None = None) -> tuple[float, int]:
    """Sum of -log p(token) in nats over ids[1:], each token predicted from the ones before it.

    The model only sees block_size tokens at a time, so the sequence is cut into windows
    starting every `stride` tokens. Each window predicts its targets from the tokens inside
    it, and only the targets no earlier window has scored are counted, so every token is
    scored once. stride = block_size (the default) gives back-to-back windows, the same
    conditions as training, where a token's context is anywhere from 1 to block_size tokens.
    A smaller stride gives every token after the first window at least block_size - stride
    tokens of context, which lowers the loss but costs block_size / stride times more compute.
    window (default block_size) shrinks the windows to that many tokens, as if the model had
    been given a shorter context; stride is then measured against window instead.

    Returns (total nats, number of tokens scored).
    """
    T = check_window(window, model.config.block_size)
    stride = check_stride(stride, T)
    N = len(ids)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()  # no dropout
    windows = score_windows(N, T, stride)

    nll, count = 0.0, 0
    # Every window is T long except possibly the last one, so batch windows of equal length.
    for length in sorted({end - begin for begin, end, _ in windows}, reverse=True):
        group = [w for w in windows if w[1] - w[0] == length]
        for i in range(0, len(group), batch_size):
            chunk = group[i : i + batch_size]
            x = torch.stack([ids[b:e] for b, e, _ in chunk]).to(device)          # (b, L)
            y = torch.stack([ids[b + 1 : e + 1] for b, e, _ in chunk]).to(device)  # (b, L)
            logits, _ = model(x)                                                 # (b, L, vocab)
            logp = F.log_softmax(logits.float(), dim=-1)
            tok_nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)              # (b, L)
            for row, (_, _, n_new) in enumerate(chunk):
                nll += tok_nll[row, length - n_new :].sum().item()  # only the targets not scored yet
                count += n_new

    model.train(was_training)
    assert count == N - 1, "every token after the first should be scored exactly once"
    return nll, count


@torch.no_grad()
def cached_nll(model: GPT, ids: torch.Tensor) -> tuple[float, int]:
    """Sum of -log p(token) in nats over ids[1:], predicted the way generate(use_cache=True) does.

    Feeds the sequence through GPT.next_logits one token at a time, so each token is
    predicted from exactly what a cached sample would have had in front of it at that point:
    with learned positions, a window that restarts on its newest half whenever it fills;
    with rotary positions, a window that slides one token at a time and whose cached keys
    and values (past the first layer) still carry some of the text that has left it.
    Slow, because nothing is batched: about a millisecond per token for the small model.

    Returns (total nats, number of tokens scored).
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    seq = ids.unsqueeze(0).to(device)  # (1, N)
    cache = KVCache(model.config.n_layer)
    picked = []
    for t in range(1, seq.size(1)):
        logits = model.next_logits(seq[:, :t], cache)      # (1, vocab): the prediction for ids[t]
        logp = F.log_softmax(logits.float(), dim=-1)
        picked.append(logp[0, seq[0, t]])
    model.train(was_training)
    return -torch.stack(picked).sum().item(), len(picked)


def evaluate_text(model: GPT, tok, text: str, stride: int | None = None, batch_size: int = 64,
                  window: int | None = None, kv_cache: bool = False) -> dict:
    """Score text with model and return loss per token and bits per character.

    kv_cache=True scores it token by token through the key/value cache (cached_nll) instead
    of in windows, to measure what the cache's rule for a full window costs or gains.
    """
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    if kv_cache:
        nll, n_tokens = cached_nll(model, ids)
    else:
        nll, n_tokens = total_nll(model, ids, stride, batch_size, window)
    # The first token is never predicted (nothing comes before it), so its characters don't count.
    n_chars = len(text) - len(tok.decode(ids[:1].tolist()))
    return {
        "tokens": n_tokens,
        "chars": n_chars,
        "chars_per_token": n_chars / n_tokens,
        "loss": nll / n_tokens,                          # nats per token, comparable to the training log
        "bits_per_token": nll / n_tokens / math.log(2),
        "bits_per_char": nll / n_chars / math.log(2),    # comparable across tokenizers
    }


@torch.no_grad()
def per_target_nll(model: GPT, ids: torch.Tensor, stride: int | None = None, batch_size: int = 64,
                   window: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """-log p of every target, with how many tokens of context it was predicted from.

    Runs exactly the same windows as total_nll. Inside a window that starts at `begin`, the
    target at position p is ids[begin+p+1] and is predicted from ids[begin : begin+p+1], so
    it had p+1 tokens of context. Returns two (N-1,) tensors indexed by target: entry j-1 is
    the nats for ids[j] and the number of tokens before it that the model could see.
    """
    T = check_window(window, model.config.block_size)
    stride = check_stride(stride, T)
    N = len(ids)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    nll = torch.full((N - 1,), float("nan"), dtype=torch.float64)  # (N-1,) nats per target
    context = torch.zeros(N - 1, dtype=torch.long)                  # (N-1,) tokens of context
    windows = score_windows(N, T, stride)
    for length in sorted({end - begin for begin, end, _ in windows}, reverse=True):
        group = [w for w in windows if w[1] - w[0] == length]
        for i in range(0, len(group), batch_size):
            chunk = group[i : i + batch_size]
            x = torch.stack([ids[b:e] for b, e, _ in chunk]).to(device)          # (b, L)
            y = torch.stack([ids[b + 1 : e + 1] for b, e, _ in chunk]).to(device)  # (b, L)
            logits, _ = model(x)                                                 # (b, L, vocab)
            logp = F.log_softmax(logits.float(), dim=-1)
            tok_nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1).double().cpu()  # (b, L)
            for row, (b, e, n_new) in enumerate(chunk):
                first = length - n_new                     # positions first..L-1 are new targets
                # position p predicts ids[b+p+1], which is target index b+p
                nll[b + first : e] = tok_nll[row, first:]
                context[b + first : e] = torch.arange(first + 1, length + 1)

    model.train(was_training)
    assert not nll.isnan().any() and (context > 0).all(), "every token after the first should be scored exactly once"
    return nll, context


def nll_by_context(model: GPT, ids: torch.Tensor, stride: int | None = None, batch_size: int = 64,
                   window: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """total_nll split up by how many tokens of context each prediction had.

    Returns two (T,) tensors, where T is the window (block_size by default): entry c-1 holds
    the summed nats and the number of targets that were predicted from c tokens of context.
    Their sums are total_nll.
    """
    T = check_window(window, model.config.block_size)
    nll, context = per_target_nll(model, ids, stride, batch_size, window)
    sums = torch.zeros(T, dtype=torch.float64).index_add_(0, context - 1, nll)       # (T,)
    count = torch.bincount(context - 1, minlength=T)                                   # (T,)
    return sums, count


def token_char_counts(tok, ids: list[int] | torch.Tensor) -> torch.Tensor:
    """How many characters each token adds to the text, as a (N,) tensor.

    For the character tokenizer that is 1 per token. A byte-level BPE token can cover a few
    characters, or only part of one (an accented letter is 2 bytes in UTF-8, and a merge can
    split them), so a token is credited with the characters that *start* inside it: every
    byte except the 10xxxxxx continuation bytes. The counts add up to len(text) exactly.
    """
    ids = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
    if isinstance(tok, CharTokenizer):
        return torch.ones(len(ids), dtype=torch.long)
    starts = [sum(1 for byte in tok.vocab[i] if byte & 0xC0 != 0x80) for i in range(tok.vocab_size)]
    return torch.tensor([starts[i] for i in ids], dtype=torch.long)


def context_buckets(T: int) -> list[tuple[int, int]]:
    """Context lengths 1..T grouped by powers of two: (1, 1), (2, 2), (3, 4), (5, 8), ... (.., T)."""
    buckets, lo = [(1, 1)], 2
    while lo <= T:
        hi = min(2 * (lo - 1), T)
        buckets.append((lo, hi))
        lo = hi + 1
    return buckets


def loss_by_context(model: GPT, tok, text: str, stride: int | None = None, batch_size: int = 64,
                    window: int | None = None) -> list[dict]:
    """Score text and report the loss for each bucket of context lengths (see context_buckets).

    Each row has the context range in tokens, the number of targets in it, their share of all
    targets, the loss in nats per token and in bits per token. For the character tokenizer a
    token is a character, so bits per token is bits per character.
    """
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    nll, count = nll_by_context(model, ids, stride, batch_size, window)
    total = count.sum().item()
    rows = []
    for lo, hi in context_buckets(len(count)):
        n = count[lo - 1 : hi].sum().item()
        if n == 0:
            continue  # with a small stride, short contexts only happen in the first window
        loss = nll[lo - 1 : hi].sum().item() / n
        rows.append({"context": (lo, hi), "targets": n, "share": n / total,
                     "loss": loss, "bits_per_token": loss / math.log(2)})
    return rows


def loss_by_char_context(model: GPT, tok, text: str, stride: int | None = None, batch_size: int = 64,
                         window: int | None = None) -> list[dict]:
    """Like loss_by_context, but measures context in characters and loss in bits per character.

    A BPE model's 64-token window holds about twice as many characters as the character
    model's, so "16 tokens of context" means different things for the two. Counting the
    characters the prediction could see instead puts both models on the same axis. Each
    target is put in a power-of-two bucket by the characters its context tokens spell out
    (see token_char_counts), and each row reports the bucket's bits per character: its nats
    over the characters its target tokens spell out, so the rows add back up to
    evaluate_text's bits per character.
    """
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    nll, context = per_target_nll(model, ids, stride, batch_size, window)  # (N-1,), (N-1,)
    chars = token_char_counts(tok, ids)                              # (N,) characters per token
    cum = torch.cat([torch.zeros(1, dtype=torch.long), chars.cumsum(0)])  # (N+1,) chars before each id
    j = torch.arange(1, len(ids))                                     # (N-1,) id index of each target
    # Target ids[j] was predicted from ids[j-c : j]. A context that is only the tail of one
    # multi-byte character starts no character; count it as 1 so it lands in the first bucket.
    ctx_chars = (cum[j] - cum[j - context]).clamp(min=1)              # (N-1,)
    tgt_chars = chars[1:]                                             # (N-1,) characters each target adds

    top = 1 << (int(ctx_chars.max()) - 1).bit_length()  # round up to a power of two, so buckets line up across models
    total = len(j)
    rows = []
    for lo, hi in context_buckets(top):
        mask = (ctx_chars >= lo) & (ctx_chars <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        nats, n_chars = nll[mask].sum().item(), int(tgt_chars[mask].sum())
        rows.append({"context": (lo, hi), "targets": n, "share": n / total, "chars": n_chars,
                     "tokens_of_context": context[mask].double().mean().item(),
                     "loss": nats / n, "bits_per_char": nats / max(n_chars, 1) / math.log(2)})
    return rows

# The kinds of character --by-class reports on, in the order its tables list them.
CHAR_CLASSES = (
    "word start, lowercase",
    "word start, capital",
    "inside a word, lowercase",
    "inside a word, capital",
    "space",
    "newline",
    "punctuation",
)


def char_classes(text: str) -> torch.Tensor:
    """The CHAR_CLASSES index of every character of text, as a (len(text),) tensor.

    A letter is inside a word when the character before it is a letter, or an apostrophe
    that itself follows a letter ("I'll", "o'er"); otherwise it starts a word, so the "t" of
    "'tis" and the "d" of "well-a-day"'s last part are word starts. Every character that is
    not a letter, a space or a newline counts as punctuation (Tiny Shakespeare has no digits).
    """
    classes = torch.empty(len(text), dtype=torch.long)
    for i, ch in enumerate(text):
        if ch.isalpha():
            prev = text[i - 1] if i >= 1 else ""
            inside = prev.isalpha() or (prev == "'" and i >= 2 and text[i - 2].isalpha())
            classes[i] = (2 if inside else 0) + (1 if ch.isupper() else 0)
        elif ch == " ":
            classes[i] = 4
        elif ch == "\n":
            classes[i] = 5
        else:
            classes[i] = 6
    return classes


def class_rows(nll: torch.Tensor, text: str) -> list[dict]:
    """Group per-character nats by the kind of character predicted.

    nll is (len(text)-1,): entry j-1 is the nats spent on text[j] (the first character is
    never predicted). Each row has the class, how many characters of it were predicted, their
    share of all characters, their share of all the bits (where the model's surprise goes),
    and the class's own bits per character. The rows' bits add back up to the total.
    """
    if len(nll) != len(text) - 1:
        raise ValueError(f"expected one value per character after the first ({len(text) - 1}), got {len(nll)}")
    target_class = char_classes(text)[1:]                                                   # (N-1,)
    K = len(CHAR_CLASSES)
    sums = torch.zeros(K, dtype=torch.float64).index_add_(0, target_class, nll.double())   # (K,) nats
    counts = torch.bincount(target_class, minlength=K)                                      # (K,)
    total_nats, total_chars = sums.sum().item(), len(nll)
    rows = []
    for k, name in enumerate(CHAR_CLASSES):
        n = int(counts[k])
        if n == 0:
            continue
        rows.append({"class": name, "chars": n, "share": n / total_chars,
                     "bits_share": sums[k].item() / total_nats,
                     "bits_per_char": sums[k].item() / n / math.log(2)})
    return rows


def loss_by_char_class(model: GPT, tok, text: str, stride: int | None = None, batch_size: int = 64,
                       window: int | None = None) -> list[dict]:
    """Score text with a character model and report bits per character for each CHAR_CLASSES kind.

    Uses exactly the windows of total_nll (per_target_nll), so the rows add back up to
    evaluate_text's bits per character. Only for the character tokenizer: a BPE token can
    hold a word start, the rest of the word and the space after it, so its nats can't be
    split between kinds of character.
    """
    if not isinstance(tok, CharTokenizer):
        raise ValueError("loss by kind of character needs a character-level checkpoint: a BPE token "
                         "covers several kinds of character at once")
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    nll, _ = per_target_nll(model, ids, stride, batch_size, window)  # (N-1,)
    return class_rows(nll, text)


def class_context_rows(nll: torch.Tensor, context: torch.Tensor, text: str) -> list[dict]:
    """Group per-character nats by kind of character AND by how much context it was predicted from.

    nll and context are (len(text)-1,), as per_target_nll returns them for a character model:
    entry j-1 is the nats spent on text[j] and how many characters before it the model could
    see. Each row is one cell of a (kind of character) x (context bucket) table: the class (or
    "all" for every character together), the context range in characters (context_buckets),
    the number of characters in the cell, their bits per character and its standard error.
    Empty cells are left out. A class's cells add back up to its class_rows row, and the
    "all" cells to loss_by_context's buckets.
    """
    if len(nll) != len(text) - 1 or len(context) != len(nll):
        raise ValueError(f"expected one value per character after the first ({len(text) - 1}), "
                         f"got {len(nll)} losses and {len(context)} context lengths")
    target_class = char_classes(text)[1:]                     # (N-1,)
    bits = nll.double() / math.log(2)                          # (N-1,) bits per target
    top = 1 << (int(context.max()) - 1).bit_length() if len(context) else 1  # power of two, as in loss_by_char_context
    rows = []
    for k, name in [*enumerate(CHAR_CLASSES), (None, "all")]:
        in_class = torch.ones_like(target_class, dtype=torch.bool) if k is None else target_class == k
        for lo, hi in context_buckets(top):
            mask = in_class & (context >= lo) & (context <= hi)  # (N-1,)
            n = int(mask.sum())
            if n == 0:
                continue
            cell = bits[mask]
            stderr = (cell.std() / math.sqrt(n)).item() if n > 1 else float("nan")
            rows.append({"class": name, "context": (lo, hi), "chars": n,
                         "bits_per_char": cell.mean().item(), "stderr": stderr})
    return rows


def loss_by_class_and_context(model: GPT, tok, text: str, stride: int | None = None, batch_size: int = 64,
                              window: int | None = None) -> list[dict]:
    """Score text with a character model and split bits per character by kind of character and context.

    The two breakdowns of --by-class and --by-context crossed: does a kind of character get
    easier as the model sees more of the text before it? Uses exactly the windows of
    total_nll, so each class's cells average back to loss_by_char_class and the "all" cells
    to loss_by_context. Character checkpoints only, for the same reason as loss_by_char_class.
    """
    if not isinstance(tok, CharTokenizer):
        raise ValueError("loss by kind of character needs a character-level checkpoint: a BPE token "
                         "covers several kinds of character at once")
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    nll, context = per_target_nll(model, ids, stride, batch_size, window)  # (N-1,), (N-1,)
    return class_context_rows(nll, context, text)


def bigram_by_char_class(tok: CharTokenizer, train_text: str, text: str, alpha: float = 1.0) -> list[dict]:
    """The same breakdown for the best bigram counted from train_text (bigram.count_table).

    A bigram sees only the previous character, so putting it next to a GPT shows which kinds
    of character the extra context helps with.
    """
    table = count_table(torch.tensor(tok.encode(train_text)), tok.vocab_size, alpha)  # (V, V)
    ids = torch.tensor(tok.encode(text))
    nll = -table[ids[:-1], ids[1:]]                                                    # (N-1,)
    return class_rows(nll, text)


# Where a newline falls in the play, in the order --by-newline lists them. Tiny Shakespeare is
# speeches of the form "\n\nNAME:\nline\nline\n\nNAME:\n...", so every newline is one of these.
NEWLINE_KINDS = (
    "after a speaker's name",
    "end of a line, speech goes on",
    "end of a speech",
    "blank line",
)
LINE_ENDS = (1, 2)  # the NEWLINE_KINDS that end a line of a speech, where line length should matter


def newline_kinds(text: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Label every newline of text by where it falls, and find where its line began.

    Returns two (len(text),) tensors. kinds[i] is the NEWLINE_KINDS index of text[i], or -1
    if it isn't a newline. A newline right after another newline (or at the very start) is a
    blank line. A line ending in ":" that follows a blank line (or starts the text) is a
    speaker's name, so a line of verse that happens to end in a colon isn't one. Any other
    line ends a speech if a blank line comes next, and otherwise the speech goes on.
    prev[i] is the index of the newline before text[i]'s line, or -1 if the line starts the
    text; the line holds i - prev[i] - 1 characters before its newline.
    """
    kinds = torch.full((len(text),), -1, dtype=torch.long)
    prev = torch.full((len(text),), -1, dtype=torch.long)
    last = -1                                   # index of the most recent newline
    for i, ch in enumerate(text):
        prev[i] = last
        if ch != "\n":
            continue
        start = last + 1                        # first character of this newline's line
        if i == start:
            kinds[i] = 3                        # nothing on the line: a blank line
        elif text[i - 1] == ":" and (start == 0 or kinds[last] == 3):
            kinds[i] = 0                        # "NAME:" on its own line, after a blank line
        elif i + 1 == len(text) or text[i + 1] == "\n":
            kinds[i] = 2
        else:
            kinds[i] = 1
        last = i
    return kinds, prev


def _newline_targets(nll: torch.Tensor, context: torch.Tensor, text: str):
    """The newline targets of a character model's per_target_nll, with their kind, line length
    and whether the start of their line was inside the context they were predicted from."""
    if len(nll) != len(text) - 1 or len(context) != len(nll):
        raise ValueError(f"expected one value per character after the first ({len(text) - 1}), "
                         f"got {len(nll)} losses and {len(context)} context lengths")
    kinds, prev = newline_kinds(text)                    # (len(text),), (len(text),)
    j = torch.arange(1, len(text))                       # (N-1,) text index of each target
    kind, p = kinds[1:], prev[1:]                        # (N-1,)
    line_len = j - p - 1                                 # (N-1,) characters on the line before the target
    # Target j was predicted from text[j-c : j]. It could see where its line began if that
    # reaches back to the newline before the line, or to the start of the text for the first line.
    in_view = (j - context) <= p.clamp(min=0)            # (N-1,)
    bits = nll.double() / math.log(2)                    # (N-1,)
    return kind, line_len, in_view, bits


def _mean_and_stderr(x: torch.Tensor) -> tuple[float, float]:
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    return x.mean().item(), (x.std() / math.sqrt(n)).item() if n > 1 else float("nan")


def newline_rows(nll: torch.Tensor, context: torch.Tensor, text: str) -> list[dict]:
    """Bits per character on newlines, split by NEWLINE_KINDS and by whether the line start was in view.

    nll and context are (len(text)-1,), as per_target_nll returns them for a character model.
    Each row is one kind of newline (then "all newlines"): how many there are, their share of
    the newlines and of all the bits spent on the text, their bits per character with its
    standard error, the average length of their lines, and the same bits split into the
    predictions that could see back to the start of the line and those that couldn't (None
    when a side is empty). The "all newlines" row is the "newline" row of --by-class.
    """
    kind, line_len, in_view, bits = _newline_targets(nll, context, text)
    total_bits, n_newlines = bits.sum().item(), int((kind >= 0).sum())
    rows = []
    for k, name in [*enumerate(NEWLINE_KINDS), (None, "all newlines")]:
        mask = kind >= 0 if k is None else kind == k
        n = int(mask.sum())
        if n == 0:
            continue
        mean, stderr = _mean_and_stderr(bits[mask])
        row = {"kind": name, "count": n, "share": n / n_newlines, "bits_share": bits[mask].sum().item() / total_bits,
               "bits_per_char": mean, "stderr": stderr, "line_length": line_len[mask].double().mean().item()}
        for side, sel in (("in_view", mask & in_view), ("out_of_view", mask & ~in_view)):
            m = int(sel.sum())
            row[side] = {"count": m, "bits_per_char": bits[sel].mean().item()} if m else None
        rows.append(row)
    return rows


def line_end_rows(nll: torch.Tensor, context: torch.Tensor, text: str, width: int = 8) -> list[dict]:
    """Bits per character on the newlines that end a line of a speech, by how long the line is.

    If the model decides where a line of verse ends by how long it already is, it has to see
    back to where the line began. This groups the LINE_ENDS newlines by line length, in
    buckets of `width` characters (1-8, 9-16, ...), and gives each bucket's count, bits per
    character with standard error, and the share of its newlines whose line start was inside
    the context. Scoring the same text with two --window sizes then shows whether a line's
    newline gets cheaper exactly when its start comes into view.
    """
    kind, line_len, in_view, bits = _newline_targets(nll, context, text)
    is_end = (kind == LINE_ENDS[0]) | (kind == LINE_ENDS[1])  # (N-1,)
    if not is_end.any():
        return []
    rows = []
    for lo in range(1, int(line_len[is_end].max()) + 1, width):
        hi = lo + width - 1
        mask = is_end & (line_len >= lo) & (line_len <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        mean, stderr = _mean_and_stderr(bits[mask])
        rows.append({"length": (lo, hi), "count": n, "bits_per_char": mean, "stderr": stderr,
                     "in_view": int((mask & in_view).sum()) / n})
    return rows


def loss_by_newline(model: GPT, tok, text: str, stride: int | None = None, batch_size: int = 64,
                    window: int | None = None) -> tuple[list[dict], list[dict]]:
    """Score text with a character model and break the newlines down (newline_rows, line_end_rows).

    Uses exactly the windows of total_nll, so "all newlines" matches the newline row of
    loss_by_char_class. Character checkpoints only, since a BPE token can hold a newline and
    the name or line after it.
    """
    if not isinstance(tok, CharTokenizer):
        raise ValueError("loss by kind of newline needs a character-level checkpoint: a BPE token "
                         "can hold a newline together with other characters")
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    nll, context = per_target_nll(model, ids, stride, batch_size, window)  # (N-1,), (N-1,)
    return newline_rows(nll, context, text), line_end_rows(nll, context, text)


# A word for counting syllables: letters, with apostrophes inside ("lov'd", "o'er", "I'll").
SYLLABLE_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
VOWELS = "aeiouy"


def word_syllables(word: str) -> int:
    """Roughly how many syllables a word has, by spelling alone (no dictionary).

    Start from the runs of vowels ("y" counts as one), so "morrow" is 2 and "beauty" 2. Then:
    a final silent "e" is dropped ("time", "fire"), but not in "-le" after a consonant
    ("little", "noble") or in "-ee"/"-ye" ("thee", "eye"), and so is the same "e" before
    "-ly", "-ful", "-ness", "-ment" or "-less" ("lovely", "hopeful"); "-ed" and "-es" are
    silent unless a t or d (for "-ed") or a hissing sound (for "-es") comes before them
    ("walked" 1, "wanted" 2, "hopes" 1, "rises" 2), or they follow "-le" ("troubled" 2); and
    a few vowel pairs that are spoken as two syllables are split ("being", "doing", "quiet",
    "cruel", "Gremio", "Romeo", "Mantua"). An apostrophe marks a vowel the verse leaves out, so
    "lov'd" is 1 and "o'er" 1. Every word has at least one syllable. It is a heuristic: it
    gets compounds and odd spellings wrong ("wherefore" 3, "business" 3), and it counts every
    syllable a modern reader would say, where the verse sometimes runs two together.
    """
    w = word.lower().replace("'", "")
    n = len(re.findall(f"[{VOWELS}]+", w))
    if n > 1 and w.endswith("e") and not w.endswith(("ee", "ye")) and not (
            w.endswith("le") and len(w) > 2 and w[-3] not in VOWELS):
        n -= 1                                                    # silent final e
    if re.search(f"[{VOWELS}][^{VOWELS}]e(ly|ful|ness|ment|less)s?$", w):
        n -= 1                                                    # the same e inside "lovely", "hopeful"
    stem_le = len(w) > 4 and w[-3] == "l" and w[-4] not in VOWELS + "lrw"  # "troubl-ed", not "call-ed"
    if n > 1 and len(w) > 3 and w[-3] not in VOWELS and not stem_le and (
            (w.endswith("ed") and w[-3] not in "td") or (w.endswith("es") and w[-3] not in "sxzcg")):
        n -= 1                                                    # silent -ed / -es
    # Vowel pairs inside one run that are really two syllables: "ia"/"io" ("Gremio", "dial"),
    # except after c, s or t and before n, u or l ("-tion", "-cious", "-cial", but "Lucentio"
    # splits); "eo"/"eu", but not "eop" ("Romeo", not "people"); "ua"/"uo" and "uel"/"uet",
    # but not after q or g, where the u is part of the consonant ("Mantua", "cruel", not
    # "language"); a vowel before "-ing" ("being"); and "iet" ("quiet", "Juliet").
    n += len(re.findall(r"(?<![cst])i[ao]|[cst]i[ao](?![nul])|e[ou](?!p)|(?<![qg])u[ao]|[aeiouy]ing|iet"
                        r"|(?<![qg])ue[lt]", w))
    return max(n, 1)


def count_syllables(line: str) -> int:
    """Rough syllables in a line of text: word_syllables summed over its words."""
    return sum(word_syllables(w) for w in SYLLABLE_WORD.findall(line))


def count_words(line: str) -> int:
    return len(SYLLABLE_WORD.findall(line))


# What --by-syllables groups the line ends by, besides their length in characters.
LINE_FEATURES = {"syllables": count_syllables, "words": count_words}


def prose_speeches(text: str) -> torch.Tensor:
    """(len(text),) bool tensor: True for every character of a speech written in prose.

    Verse in Tiny Shakespeare starts every line with a capital, while prose is broken wherever
    the page ran out, so its lines often start in the middle of a sentence. A speech (the
    text between blank lines, after its speaker's name) counts as prose if any of its lines
    starts with a lowercase letter. A short prose speech whose lines all happen to start with
    a capital is counted as verse. The newline that ends a speech's last line belongs to it.
    """
    out = torch.zeros(len(text), dtype=torch.bool)
    pos = 0
    for block in text.split("\n\n"):
        lines = block.split("\n")
        body = lines[1:] if lines[0].endswith(":") else lines     # leave out the speaker's name
        if _is_prose(body):
            out[pos : pos + len(block) + 1] = True                  # the block and its last newline
        pos += len(block) + 2
    return out


def _is_prose(body: list[str]) -> bool:
    """A speech is prose if any line of it (the speaker's name left out) starts in lowercase."""
    return any(line[:1].islower() for line in body)


def _group_residuals(b: torch.Tensor, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each value of b minus the average of its group, where key gives every value a group id.

    b and key are (M,). Returns the (M,) residuals and an (M,) bool mask of the values that
    share their group with at least one other, since a group of one has a residual of zero by
    construction and says nothing.
    """
    _, group = torch.unique(key, return_inverse=True)                                     # (M,) group id
    sums = torch.zeros(int(group.max()) + 1, dtype=torch.float64).index_add_(0, group, b.double())  # (G,)
    sizes = torch.bincount(group)                                                          # (G,)
    return b - (sums / sizes)[group], sizes[group] > 1


def line_feature_rows(nll: torch.Tensor, context: torch.Tensor, text: str, feature: str = "syllables",
                      lo: int | None = None, hi: int | None = None, control: str | None = None,
                      speeches: str | None = None) -> tuple[list[dict], int]:
    """Bits on the newlines that end a line of a speech, by the line's syllables (or words),
    compared with other lines of exactly the same length in characters and the same kind of end.

    line_end_rows shows the model tracks how long a line is. Verse is measured in syllables,
    not letters (iambic pentameter is ten), so the question is whether a newline gets cheaper
    when the line has the "right" number of syllables even with its length in characters
    fixed. Only the predictions that could see back to where their line began are used,
    since the model can't count what it can't see; the second value returned is how many
    LINE_ENDS newlines were left out because their line start was out of view.

    Every kept newline gets a residual: its bits minus the average bits of the kept newlines
    on lines of the same number of characters that end the same way (the speech goes on, or
    it ends, which is far cheaper because last lines end in a full stop), and, if control
    names another LINE_FEATURES count, with the same value of that too, so syllables can be
    compared at a fixed number of words. If the model only counted characters, the residuals
    would average to zero for every syllable count. speeches="verse" or "prose" keeps only
    the line ends of that kind of speech (prose_speeches), since prose lines don't scan and
    are broken wherever the page ran out. Lines in a group of one are dropped, since their
    residual is zero by construction. Each row is one value of the feature (lo and below and hi and above are
    pooled; by default the ends of the range seen): how many newlines, the average characters
    and feature value of their lines, the newline's bits per character with standard error,
    and the average residual with its standard error.
    """
    for name in (feature, control):
        if name is not None and name not in LINE_FEATURES:
            raise ValueError(f"feature and control must be one of {sorted(LINE_FEATURES)}, got {name!r}")
    if control == feature:
        raise ValueError(f"can't hold {feature!r} fixed while grouping by it")
    if speeches not in (None, "verse", "prose"):
        raise ValueError(f"speeches must be None, 'verse' or 'prose', got {speeches!r}")
    kind, line_len, in_view, bits = _newline_targets(nll, context, text)  # (N-1,) each
    is_end = (kind == LINE_ENDS[0]) | (kind == LINE_ENDS[1])               # (N-1,)
    if speeches is not None:
        prose = prose_speeches(text)[1:]                                   # (N-1,) by target
        is_end = is_end & (prose if speeches == "prose" else ~prose)
    keep = is_end & in_view
    left_out = int((is_end & ~in_view).sum())
    targets = keep.nonzero().flatten()                     # (M,) target t predicts the newline text[t+1]
    if len(targets) == 0:
        return [], left_out
    _, prev = newline_kinds(text)
    lines = [text[int(prev[t + 1]) + 1 : t + 1] for t in targets.tolist()]  # each line, without its newline
    value = torch.tensor([LINE_FEATURES[feature](line) for line in lines])  # (M,)
    length, b = line_len[targets], bits[targets]                             # (M,)

    # Residual against the other newlines in the same group (a fixed effect per group): the
    # same line length and kind of end, and the same value of the control feature if there is one.
    key = length * 2 + (kind[targets] == LINE_ENDS[1]).long()                  # (M,) one id per (length, kind)
    if control is not None:
        other = torch.tensor([LINE_FEATURES[control](line) for line in lines])  # (M,)
        key = key * (int(other.max()) + 1) + other                              # one id per (length, kind, other)
    resid, shared = _group_residuals(b, key)                                    # (M,), (M,)

    lo = int(value.min()) if lo is None else lo
    hi = int(value.max()) if hi is None else hi
    if lo > hi:
        raise ValueError(f"lo ({lo}) must not be above hi ({hi})")
    rows = []
    for v in range(lo, hi + 1):
        if v == lo and v == hi:
            mask, label = torch.ones_like(shared), "any"
        elif v == lo:
            mask, label = value <= v, f"{v} or fewer" if v > int(value.min()) else str(v)
        elif v == hi:
            mask, label = value >= v, f"{v} or more" if v < int(value.max()) else str(v)
        else:
            mask, label = value == v, str(v)
        mask = mask & shared
        n = int(mask.sum())
        if n == 0:
            continue
        mean, stderr = _mean_and_stderr(b[mask])
        r_mean, r_stderr = _mean_and_stderr(resid[mask])
        rows.append({feature: label, "count": n, "line_length": length[mask].double().mean().item(),
                     "mean_" + feature: value[mask].double().mean().item(), "bits_per_char": mean,
                     "stderr": stderr, "vs_same_length": r_mean, "vs_stderr": r_stderr})
    return rows, left_out


# The tables --by-syllables prints: (title, feature, control, speeches, lo, hi).
SYLLABLE_TABLES = (
    ("by syllables, against lines of the same length", "syllables", None, None, 7, 13),
    ("by syllables, against lines of the same length and number of words", "syllables", "words", None, 7, 13),
    ("by words, against lines of the same length and number of syllables", "words", "syllables", None, 4, 10),
    ("by syllables, verse speeches only, against lines of the same length", "syllables", None, "verse", 7, 13),
    ("by syllables, prose speeches only, against lines of the same length", "syllables", None, "prose", 7, 13),
)


def loss_by_syllables(model: GPT, tok, text: str, stride: int | None = None, batch_size: int = 64,
                      window: int | None = None) -> tuple[list[tuple[str, str, list[dict]]], int]:
    """Score text with a character model and group its line-ending newlines by syllables and by
    words (line_feature_rows), as the SYLLABLE_TABLES list them.

    Returns [(title, feature, rows), ...] and how many line ends (of the first table, which
    has them all) were left out because the start of their line was out of view. Character
    checkpoints only, like --by-newline.
    """
    if not isinstance(tok, CharTokenizer):
        raise ValueError("loss by syllables needs a character-level checkpoint: a BPE token "
                         "can hold a newline together with other characters")
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    nll, context = per_target_nll(model, ids, stride, batch_size, window)  # (N-1,), (N-1,)
    tables, left_out = [], None
    for title, feature, control, speeches, lo, hi in SYLLABLE_TABLES:
        rows, n = line_feature_rows(nll, context, text, feature, lo, hi, control, speeches)
        left_out = n if left_out is None else left_out
        tables.append((title, feature, rows))
    return tables, left_out


def speech_line_positions(text: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Where each line-ending newline falls in its speech, and the clue that the speech is prose.

    Returns two (len(text),) tensors. position[i] is 1 if text[i] is the newline that ends the
    first line after a speaker's name, 2 for the second line and so on, and 0 for every other
    character, including the lines of a speech whose name isn't in the text (the validation
    split starts in the middle of one). lower[i] is, for the same newlines, the index of the
    latest line start in that speech, up to and including this newline's own line, whose
    first character is a lowercase letter, or -1 if there is none yet. A lowercase line
    start is what prose_speeches calls a speech prose by, so it is the clue a model could use.
    """
    kinds, prev = newline_kinds(text)
    position = torch.zeros(len(text), dtype=torch.long)
    lower = torch.full((len(text),), -1, dtype=torch.long)
    line, known, last_lower = 0, False, -1
    for i in (kinds >= 0).nonzero().flatten().tolist():          # the newlines, in order
        k = int(kinds[i])
        if k == 0:                                                # a speaker's name: a speech starts
            line, known, last_lower = 0, True, -1
        elif k == 3:                                              # a blank line: between speeches
            known = False
        else:                                                     # one of LINE_ENDS
            start = int(prev[i]) + 1                              # first character of this line
            if text[start].islower():
                last_lower = start
            line += 1
            if known:
                position[i], lower[i] = line, last_lower
    return position, lower


def speech_line_rows(nll: torch.Tensor, context: torch.Tensor, text: str,
                     max_position: int = 5) -> tuple[list[dict], int]:
    """Bits on the newlines that end a line of a speech, by the line's place in its speech
    (first line after the name, second, ...), for verse and prose speeches apart.

    --by-syllables found that most of the syllable effect is the model telling prose from
    verse. A prose line can stop anywhere, so the question here is how soon in a speech the
    model starts treating it as prose. nll and context are (len(text)-1,), as per_target_nll
    returns them for a character model. As in line_feature_rows, only the line ends whose
    line start was in view are used (the second value returned is how many were left out),
    and each newline gets a residual against every kept line end, verse and prose together,
    on a line of the same length in characters that ends the same way, so a row that costs
    what any line of its length would cost sits at zero.

    Each row is one place in the speech (1 to max_position, the last one pooling every line
    from there on, then "all") for one kind of speech: how many line ends, their average line
    length, bits per character and residual ("vs_same") with standard errors, and the same
    split by whether the latest lowercase line start of the speech (speech_line_positions)
    was inside the context the newline was predicted from ("clue_in_view" and "no_clue",
    None when a side is empty). Verse speeches have no lowercase line starts, so for them
    every line end is on the "no_clue" side.
    """
    if not isinstance(max_position, int) or isinstance(max_position, bool) or max_position < 1:
        raise ValueError(f"max_position must be a positive integer, got {max_position!r}")
    kind, line_len, in_view, bits = _newline_targets(nll, context, text)  # (N-1,) each
    is_end = (kind == LINE_ENDS[0]) | (kind == LINE_ENDS[1])               # (N-1,)
    keep = is_end & in_view
    left_out = int((is_end & ~in_view).sum())
    targets = keep.nonzero().flatten()                 # (M,) target t predicts the newline text[t+1]
    if len(targets) == 0:
        return [], left_out
    key = line_len[targets] * 2 + (kind[targets] == LINE_ENDS[1]).long()  # (M,) one id per (length, kind)
    b = bits[targets]                                                       # (M,)
    resid, shared = _group_residuals(b, key)                                # (M,), (M,)

    position, lower = speech_line_positions(text)                          # (len(text),) each
    j = targets + 1                                                         # (M,) text index of the newline
    place = position[j]                                                     # (M,) 0 if unknown
    prose = prose_speeches(text)[j]                                         # (M,)
    # Target t was predicted from text[j-c : j], with c its context length.
    clue = lower[j] >= j - context[targets]                                 # (M,) False when lower is -1
    length = line_len[targets]

    def summary(mask):
        n = int(mask.sum())
        if n == 0:
            return None
        mean, stderr = _mean_and_stderr(b[mask])
        r_mean, r_stderr = _mean_and_stderr(resid[mask])
        return {"count": n, "line_length": length[mask].double().mean().item(), "bits_per_char": mean,
                "stderr": stderr, "vs_same": r_mean, "vs_stderr": r_stderr}

    rows = []
    places = [(v, place == v, str(v)) for v in range(1, max_position)]
    places += [(max_position, place >= max_position, f"{max_position} or later"), (None, place > 0, "all")]
    for _, at, label in places:
        for speeches, sel in (("verse", ~prose), ("prose", prose)):
            mask = at & sel & shared
            row = summary(mask)
            if row is None:
                continue
            rows.append({"line": label, "speeches": speeches, **row,
                         "clue_in_view": summary(mask & clue), "no_clue": summary(mask & ~clue)})
    return rows, left_out


def loss_by_speech_line(model: GPT, tok, text: str, stride: int | None = None, batch_size: int = 64,
                        window: int | None = None) -> tuple[list[dict], int]:
    """Score text with a character model and group its line-ending newlines by their place in
    the speech, verse and prose apart (speech_line_rows). Character checkpoints only."""
    if not isinstance(tok, CharTokenizer):
        raise ValueError("loss by line of speech needs a character-level checkpoint: a BPE token "
                         "can hold a newline together with other characters")
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    nll, context = per_target_nll(model, ids, stride, batch_size, window)  # (N-1,), (N-1,)
    return speech_line_rows(nll, context, text)


# The longest name --swap-speaker puts in. Prose first lines run to about 54 characters, and the
# name, its ":" and newline and the whole line have to fit in the 64-character window together.
SWAP_NAME_LENGTH = 8


def speaker_prose_shares(text: str) -> dict[str, tuple[int, int]]:
    """name -> (speeches, prose speeches) for every speaker of text.

    A speech is a block between blank lines whose first line is "NAME:", the same way
    prose_speeches reads the text, and it is prose by the same rule (_is_prose).
    """
    shares = {}
    for block in text.split("\n\n"):
        lines = block.split("\n")
        if len(lines) < 2 or not lines[0].endswith(":"):
            continue
        n, p = shares.get(lines[0][:-1], (0, 0))
        shares[lines[0][:-1]] = (n + 1, p + int(_is_prose(lines[1:])))
    return shares


def pick_swap_speakers(train_text: str, k: int = 3, min_speeches: int = 40,
                       max_length: int = SWAP_NAME_LENGTH) -> tuple[list[str], list[str]]:
    """The k speakers of the training text who speak in prose most often, and the k who do least.

    Only speakers with at least min_speeches speeches count, so a share isn't one or two
    speeches, and only names of at most max_length characters, so they fit in the window next
    to a full line. Ties go to the speaker with more speeches, then by name.
    """
    for name, v in (("k", k), ("min_speeches", min_speeches), ("max_length", max_length)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(f"{name} must be a positive integer, got {v!r}")
    pool = [(p / n, n, name) for name, (n, p) in speaker_prose_shares(train_text).items()
            if n >= min_speeches and len(name) <= max_length]
    if len(pool) < 2 * k:
        raise ValueError(f"need {2 * k} speakers with at least {min_speeches} speeches and names of at most "
                         f"{max_length} characters, found {len(pool)}")
    prose = sorted(pool, key=lambda r: (-r[0], -r[1], r[2]))[:k]
    verse = sorted(pool, key=lambda r: (r[0], -r[1], r[2]))[:k]
    return [r[2] for r in prose], [r[2] for r in verse]


def first_lines(text: str) -> list[tuple[int, int, int]]:
    """(name_start, line_start, newline) for the first line of every speech whose name is in text.

    text[name_start : line_start - 2] is the speaker's name, text[line_start - 2 : line_start]
    is ":\n", and text[line_start : newline] is the first line, ended by the newline text[newline].
    """
    position, _ = speech_line_positions(text)
    _, prev = newline_kinds(text)
    out = []
    for j in (position == 1).nonzero().flatten().tolist():
        s = int(prev[j]) + 1            # the line's first character; text[s-1] ends "NAME:"
        a = int(prev[s - 1]) + 1        # the name's first character
        out.append((a, s, j))
    return out


@torch.no_grad()
def speaker_swap_bits(model: GPT, tok: CharTokenizer, text: str, names: list[str], window: int | None = None,
                      batch_size: int = 64) -> tuple[dict, int]:
    """Bits on the first line of every speech, scored under its real speaker's name and under each of names.

    For each first line, the text before it is rebuilt with another name in place of the real
    one, and the line is predicted from inside the last `window` characters up to its newline.
    So every name gets the same amount of context, and the only thing that changes is the name
    (a shorter name lets a few more characters of the speech before it into view). A line is
    used only if its window holds every name whole, the real one included, along with its ":",
    its newline and the line itself, so the model can see who is speaking at every character;
    the rest are counted in the second value returned.

    Returns a dict of tensors over the M lines used: "prose" (M,) bool, whether the real speech
    is prose (prose_speeches); "length" (M,) characters on the line; "newline" (M, 1 + K) bits
    on the newline that ends the line, column 0 under the real name and column 1 + i under
    names[i]; "line" (M, 1 + K) bits per character over the line's characters and its newline.
    """
    if not isinstance(tok, CharTokenizer):
        raise ValueError("swapping the speaker needs a character-level checkpoint: the bits per "
                         "character of a line have to line up with its characters")
    if not isinstance(names, (list, tuple)) or not names or \
            any(not isinstance(n, str) or not n or "\n" in n for n in names):
        raise ValueError(f"names must be a non-empty list of one-line, non-empty strings, got {names!r}")
    T = check_window(window, model.config.block_size)
    names = list(names)
    for n in names:
        tok.encode(n)                                   # a name the model has no characters for is refused here
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    rows, info, left_out = [], [], 0
    prose = prose_speeches(text)
    for a, s, j in first_lines(text):
        L = j - s                                       # characters on the line
        own = text[a : s - 2]
        if len(text[:a]) + min(map(len, names + [own])) + 2 + L + 1 < T + 1 or \
                max(map(len, names + [own])) + 2 + L > T:
            left_out += 1                               # too near the start of the text, or a name won't fit
            continue
        for name in [own] + names:
            # ... + name + ":\n" + line + "\n", and the last T + 1 characters of it: T inputs, T targets.
            piece = (text[max(0, a - T) : a] + name + text[s - 2 : j + 1])[-(T + 1):]
            rows.append(tok.encode(piece))
        info.append((bool(prose[j]), L))
    if not info:
        model.train(was_training)
        raise ValueError("no first line of a speech fits in the window with every name")

    K = len(names) + 1
    ids = torch.tensor(rows, dtype=torch.long)                              # (M*K, T+1)
    nll = torch.empty(len(ids), T, dtype=torch.float64)                     # (M*K, T)
    for i in range(0, len(ids), batch_size):
        x, y = ids[i : i + batch_size, :-1].to(device), ids[i : i + batch_size, 1:].to(device)  # (b, T)
        logits, _ = model(x)                                                # (b, T, vocab)
        logp = F.log_softmax(logits.float(), dim=-1)
        nll[i : i + batch_size] = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1).double().cpu()
    model.train(was_training)

    bits = (nll / math.log(2)).view(-1, K, T)                               # (M, K, T)
    length = torch.tensor([L for _, L in info], dtype=torch.long)           # (M,)
    # The last L + 1 targets of each window are the line's characters and its newline.
    keep = torch.arange(T).view(1, 1, T) >= (T - 1 - length).view(-1, 1, 1)  # (M, 1, T)
    line = (bits * keep).sum(-1) / (length + 1).view(-1, 1)                 # (M, K)
    return {"prose": torch.tensor([p for p, _ in info], dtype=torch.bool), "length": length,
            "newline": bits[:, :, -1], "line": line}, left_out


def speaker_swap_rows(scores: dict, names: list[str], prose_names: list[str],
                      verse_names: list[str]) -> list[dict]:
    """Rows comparing the bits of first lines under each name, verse and prose speeches apart.

    scores is what speaker_swap_bits returns for names. For each kind of real speech ("verse",
    "prose"), there is a row for the real names ("own name"), one for every name, and one for
    "prose speakers - verse speakers": for every line, the average over prose_names minus the
    average over verse_names. Each row holds how many lines, the bits on the newline and per
    character over the line, and the same minus the line's own-name bits ("vs_own"), with
    standard errors over lines. Differences are taken line by line, so they are paired: the
    same lines under two names.
    """
    if any(n not in names for n in prose_names + verse_names) or not prose_names or not verse_names:
        raise ValueError("prose_names and verse_names must be non-empty and among names")
    col = {n: 1 + i for i, n in enumerate(names)}

    def stats(values, own):
        out = {}
        for key in ("newline", "line"):
            v, o = values[key], own[key]
            out[key], out[key + "_stderr"] = _mean_and_stderr(v)
            out[key + "_vs_own"], out[key + "_vs_stderr"] = _mean_and_stderr(v - o)
        return out

    rows = []
    for speeches, sel in (("verse", ~scores["prose"]), ("prose", scores["prose"])):
        if not sel.any():
            continue
        nl, ln = scores["newline"][sel], scores["line"][sel]                # (m, K) each
        own = {"newline": nl[:, 0], "line": ln[:, 0]}
        n = int(sel.sum())
        rows.append({"speeches": speeches, "name": "own name", "count": n, **stats(own, own)})
        for name in names:
            rows.append({"speeches": speeches, "name": name, "count": n,
                         **stats({"newline": nl[:, col[name]], "line": ln[:, col[name]]}, own)})
        p_cols, v_cols = [col[x] for x in prose_names], [col[x] for x in verse_names]
        gap = {"newline": nl[:, p_cols].mean(1) - nl[:, v_cols].mean(1),
               "line": ln[:, p_cols].mean(1) - ln[:, v_cols].mean(1)}
        zero = {"newline": torch.zeros(n, dtype=nl.dtype), "line": torch.zeros(n, dtype=ln.dtype)}
        rows.append({"speeches": speeches, "name": "prose speakers - verse speakers", "count": n,
                     **stats(gap, zero)})
    return rows


def loss_by_speaker_swap(model: GPT, tok, train_text: str, text: str, window: int | None = None,
                         batch_size: int = 64) -> tuple[list[str], list[str], list[dict], int]:
    """Re-score the first line of every speech in text under the names of the training text's most
    prose-heavy and most verse-heavy speakers (pick_swap_speakers), and compare (speaker_swap_rows).

    If the model has learned who tends to speak in prose, a prose speech's first newline should
    get cheaper under a prose speaker's name, and a verse speech's dearer. Returns the prose
    names, the verse names, the rows and how many first lines were left out.
    """
    prose_names, verse_names = pick_swap_speakers(train_text)
    names = prose_names + verse_names
    scores, left_out = speaker_swap_bits(model, tok, text, names, window, batch_size)
    return prose_names, verse_names, speaker_swap_rows(scores, names, prose_names, verse_names), left_out


def load_checkpoint(path: str, device: str):
    ckpt = torch.load(path, map_location=device)
    tok = load_tokenizer(ckpt)
    model = GPT(GPTConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model, tok


def main():
    p = argparse.ArgumentParser(description="Bits per character on the full validation split.")
    p.add_argument("ckpts", nargs="*", default=["checkpoints/ckpt.pt"], help="checkpoint files to compare")
    p.add_argument("--data", default=DEFAULT_PATH, help="the text the checkpoints were trained on")
    p.add_argument("--stride", type=int, default=None, help="window step in tokens (default: the window)")
    p.add_argument("--window", type=int, default=None,
                   help="tokens of context each prediction may use (default: each checkpoint's block_size); "
                        "give checkpoints trained with different block sizes the same window to compare them fairly")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--by-context", nargs="?", const="tokens", choices=["tokens", "chars"], default=None,
                   help="also break each checkpoint's loss down by how much context each prediction had, "
                        "counted in tokens (the default) or in characters, which lines BPE and character models up")
    p.add_argument("--kv-cache", action="store_true",
                   help="score one token at a time through the key/value cache, the way sample.py --kv-cache "
                        "sees the text (a window that restarts when full, or slides for --pos-emb rope models)")
    p.add_argument("--by-class", action="store_true",
                   help="also break each character checkpoint's bits per character down by the kind of character "
                        "predicted (word starts, the rest of words, capitals, spaces, newlines, punctuation), "
                        "next to the best bigram counted from the training text; with --by-context as well, "
                        "also crosses the two: bits per character for each kind of character at each context length")
    p.add_argument("--by-newline", action="store_true",
                   help="also break each character checkpoint's newlines down by where they fall (after a speaker's "
                        "name, inside a speech, at the end of a speech, blank lines), split by whether the prediction "
                        "could see where the line began, and the line-ending newlines by line length")
    p.add_argument("--by-syllables", action="store_true",
                   help="also group each character checkpoint's line-ending newlines by the line's syllables "
                        "(counted from spelling) and words, against lines of the same length in characters; "
                        "use --window 64 --stride 1 so every line start is in view")
    p.add_argument("--by-speech-line", action="store_true",
                   help="also group each character checkpoint's line-ending newlines by the line's place in its "
                        "speech (first line after the name, second, ...), verse and prose speeches apart, against "
                        "lines of the same length, and prose by whether a lowercase line start was in view; "
                        "use --window 64 --stride 1 so every line start is in view")
    p.add_argument("--swap-speaker", action="store_true",
                   help="also re-score the first line of every speech under the names of the training text's "
                        "3 most prose-heavy and 3 most verse-heavy speakers, to see whether a character "
                        "checkpoint has learned who tends to speak in prose (each line gets its own window, "
                        "of --window characters)")
    args = p.parse_args()
    if args.kv_cache and (args.stride is not None or args.window is not None or args.by_context or args.by_class
                          or args.by_newline or args.by_syllables or args.by_speech_line or args.swap_speaker):
        p.error("--kv-cache decides each prediction's context itself, so it can't be combined with "
                "--stride, --window, --by-context, --by-class, --by-newline, --by-syllables, --by-speech-line "
                "or --swap-speaker")

    device = pick_device(args.device)
    train_text, val_text = split_text(load_dataset(args.data))  # the same characters train.py validates on
    print(f"validation split: {len(val_text):,} characters\n")

    rows, breakdowns, by_class, crossed, newlines, syllables, speech_lines = [], [], [], [], [], [], []
    swaps = []
    for path in args.ckpts:
        model, tok = load_checkpoint(path, device)
        try:
            window = check_window(args.window, model.config.block_size)
            check_stride(args.stride, window)
        except ValueError as e:
            p.error(f"{path}: {e}")
        if args.by_class and not isinstance(tok, CharTokenizer):
            p.error(f"{path}: --by-class needs character-level checkpoints, since a BPE token covers "
                    "several kinds of character at once")
        if args.by_newline and not isinstance(tok, CharTokenizer):
            p.error(f"{path}: --by-newline needs character-level checkpoints, since a BPE token can hold "
                    "a newline together with other characters")
        if args.by_syllables and not isinstance(tok, CharTokenizer):
            p.error(f"{path}: --by-syllables needs character-level checkpoints, since a BPE token can hold "
                    "a newline together with other characters")
        if args.by_speech_line and not isinstance(tok, CharTokenizer):
            p.error(f"{path}: --by-speech-line needs character-level checkpoints, since a BPE token can hold "
                    "a newline together with other characters")
        if args.swap_speaker and not isinstance(tok, CharTokenizer):
            p.error(f"{path}: --swap-speaker needs character-level checkpoints, since a BPE token can hold "
                    "a newline together with other characters")
        r = evaluate_text(model, tok, val_text, args.stride, args.batch_size, window, args.kv_cache)
        if args.by_context == "tokens":
            breakdowns.append((path, tok, loss_by_context(model, tok, val_text, args.stride, args.batch_size, window)))
        elif args.by_context == "chars":
            breakdowns.append((path, tok, loss_by_char_context(model, tok, val_text, args.stride, args.batch_size,
                                                               window)))
        if args.by_class:
            by_class.append((path, tok, loss_by_char_class(model, tok, val_text, args.stride, args.batch_size, window)))
        if args.by_class and args.by_context:
            crossed.append((path, loss_by_class_and_context(model, tok, val_text, args.stride, args.batch_size, window)))
        if args.by_newline:
            newlines.append((path, window, *loss_by_newline(model, tok, val_text, args.stride, args.batch_size, window)))
        if args.by_syllables:
            syllables.append((path, window, *loss_by_syllables(model, tok, val_text, args.stride, args.batch_size,
                                                               window)))
        if args.by_speech_line:
            speech_lines.append((path, window, *loss_by_speech_line(model, tok, val_text, args.stride,
                                                                    args.batch_size, window)))
        if args.swap_speaker:
            swaps.append((path, window, *loss_by_speaker_swap(model, tok, train_text, val_text, window,
                                                              args.batch_size)))
        kind = type(tok).__name__.replace("Tokenizer", "").lower()
        context = window * r["chars_per_token"]
        rows.append(
            f"| `{path}` | {kind} | {tok.vocab_size} | {model.num_params():,} | {r['tokens']:,} | "
            f"{r['chars_per_token']:.2f} | {context:.0f} | {r['loss']:.4f} | {r['bits_per_token']:.3f} | "
            f"**{r['bits_per_char']:.3f}** |"
        )

    print("| Checkpoint | Tokenizer | Vocab | Parameters | Val tokens | Chars/token | Context (chars) "
          "| Loss/token | Bits/token | Bits/char |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))

    def span(b):
        lo, hi = b["context"]
        return str(lo) if lo == hi else f"{lo}-{hi}"

    for path, tok, buckets in breakdowns:
        if args.by_context == "chars":
            print(f"\n`{path}` by context length (chars the prediction could see):\n")
            print("| Context (chars) | Targets | Share | Tokens of context | Bits/char |")
            print("|---|---|---|---|---|")
            for b in buckets:
                print(f"| {span(b)} | {b['targets']:,} | {b['share']:.1%} | "
                      f"{b['tokens_of_context']:.1f} | {b['bits_per_char']:.3f} |")
            continue
        unit = "chars" if isinstance(tok, CharTokenizer) else "tokens"
        print(f"\n`{path}` by context length ({unit} the prediction could see):\n")
        print(f"| Context ({unit}) | Targets | Share | Loss/token | Bits/token |")
        print("|---|---|---|---|---|")
        for b in buckets:
            print(f"| {span(b)} | {b['targets']:,} | {b['share']:.1%} | {b['loss']:.4f} | {b['bits_per_token']:.3f} |")

    if args.by_context == "chars" and len(breakdowns) > 1:
        # Every checkpoint uses the same power-of-two buckets, so their rows can sit side by side.
        spans = sorted({b["context"] for _, _, buckets in breakdowns for b in buckets})
        tables = [{b["context"]: b for b in buckets} for _, _, buckets in breakdowns]
        print("\nBits per character by context length in characters, side by side:\n")
        print("| Context (chars) | " + " | ".join(f"`{path}`" for path, _, _ in breakdowns) + " |")
        print("|---|" + "---|" * len(breakdowns))
        for s in spans:
            cells = [f"{t[s]['bits_per_char']:.3f}" if s in t else "" for t in tables]
            print(f"| {span({'context': s})} | " + " | ".join(cells) + " |")

    if by_class:
        for path, _, classes in by_class:
            print(f"\n`{path}` by kind of character predicted:\n")
            print("| Character | Count | Share of characters | Share of bits | Bits/char |")
            print("|---|---|---|---|---|")
            for c in classes:
                print(f"| {c['class']} | {c['chars']:,} | {c['share']:.1%} | {c['bits_share']:.1%} | "
                      f"{c['bits_per_char']:.3f} |")
        # Every checkpoint is scored on the same validation characters, so the rows line up, and one
        # counted bigram (over the first checkpoint's character set) is the reference for all of them.
        bigram = bigram_by_char_class(by_class[0][1], train_text, val_text)
        print("\nBits per character by kind of character, next to the best bigram counted from the training text:\n")
        print("| Character | Share of characters | Bigram (counted) | " + " | ".join(f"`{path}`" for path, _, _ in by_class)
              + " |")
        print("|---|---|---|" + "---|" * len(by_class))
        for i, b in enumerate(bigram):
            cells = [f"{b['bits_per_char']:.3f}"] + [f"{classes[i]['bits_per_char']:.3f}" for _, _, classes in by_class]
            print(f"| {b['class']} | {b['share']:.1%} | " + " | ".join(cells) + " |")

    for path, cells in crossed:
        # Pivot the cells into one row per kind of character and one column per context bucket.
        spans = sorted({c["context"] for c in cells})
        grid = {(c["class"], c["context"]): c for c in cells}
        header = "| Character | " + " | ".join(span({"context": s}) for s in spans) + " |"
        rule = "|---|" + "---|" * len(spans)
        print(f"\n`{path}` bits per character by kind of character and context length (chars the prediction "
              "could see):\n")
        print(header)
        print(rule)
        for name in (*CHAR_CLASSES, "all"):
            if any((name, s) in grid for s in spans):
                print(f"| {name} | " + " | ".join(f"{grid[name, s]['bits_per_char']:.3f}" if (name, s) in grid else ""
                                                  for s in spans) + " |")
        print("\nCharacters in each cell, and the largest standard error of a cell in the row (bits per character):\n")
        print(header + " Largest s.e. |")
        print(rule + "---|")
        for name in (*CHAR_CLASSES, "all"):
            row = [grid.get((name, s)) for s in spans]
            if not any(row):
                continue
            worst = max((c["stderr"] for c in row if c and not math.isnan(c["stderr"])), default=float("nan"))
            print(f"| {name} | " + " | ".join(f"{c['chars']:,}" if c else "" for c in row) + f" | {worst:.3f} |")

    def side(r):
        return f"{r['bits_per_char']:.3f} ({r['count']:,})" if r else ""

    for path, window, kinds, lengths in newlines:
        print(f"\n`{path}` newlines by where they fall ({window}-character window; \"in view\" means the "
              "prediction could see back to where the line began):\n")
        print("| Newline | Count | Share of newlines | Share of all bits | Line length | Bits/char | s.e. "
              "| Line start in view | Out of view |")
        print("|---|---|---|---|---|---|---|---|---|")
        for r in kinds:
            print(f"| {r['kind']} | {r['count']:,} | {r['share']:.1%} | {r['bits_share']:.1%} | "
                  f"{r['line_length']:.1f} | {r['bits_per_char']:.3f} | {r['stderr']:.3f} | "
                  f"{side(r['in_view'])} | {side(r['out_of_view'])} |")
        print(f"\n`{path}` newlines that end a line of a speech, by line length ({window}-character window):\n")
        print("| Line length (chars) | Count | Bits/char | s.e. | Line start in view |")
        print("|---|---|---|---|---|")
        for r in lengths:
            lo, hi = r["length"]
            print(f"| {lo}-{hi} | {r['count']:,} | {r['bits_per_char']:.3f} | {r['stderr']:.3f} | {r['in_view']:.0%} |")

    for path, window, tables, left_out in syllables:
        print(f"\n`{path}` newlines that end a line of a speech, by the line's syllables and words "
              f"({window}-character window; {left_out:,} line ends left out because their line start was out of view; "
              "\"vs same\" is the newline's bits minus the average for lines of the same length in characters "
              "that end the same way, the speech going on or ending, and with the same words or syllables where "
              "the title says so):")
        for title, feature, rows in tables:
            print(f"\n{title[0].upper() + title[1:]}:\n")
            print(f"| {feature.capitalize()} | Count | Line length | Bits/char | s.e. | vs same | s.e. |")
            print("|---|---|---|---|---|---|---|")
            for r in rows:
                print(f"| {r[feature]} | {r['count']:,} | {r['line_length']:.1f} | {r['bits_per_char']:.3f} | "
                      f"{r['stderr']:.3f} | {r['vs_same_length']:+.3f} | {r['vs_stderr']:.3f} |")

    def cells(r):
        if r is None:
            return " | | |"
        return f" {r['count']:,} | {r['bits_per_char']:.3f} | {r['vs_same']:+.3f} ({r['vs_stderr']:.3f}) |"

    for path, window, rows_, left_out in speech_lines:
        by = {(r["line"], r["speeches"]): r for r in rows_}
        lines = list(dict.fromkeys(r["line"] for r in rows_))
        print(f"\n`{path}` newlines that end a line of a speech, by the line's place in its speech "
              f"({window}-character window; {left_out:,} line ends left out because their line start was out of view; "
              "\"vs same\" is the newline's bits minus the average over all line ends, verse and prose, on lines of "
              "the same length in characters that end the same way, with its standard error):\n")
        print("| Line of speech | Verse lines | Bits/char | vs same | Prose lines | Bits/char | vs same |")
        print("|---|---|---|---|---|---|---|")
        for line in lines:
            print(f"| {line} |" + cells(by.get((line, "verse"))) + cells(by.get((line, "prose"))))
        print(f"\n`{path}` prose speeches only, by whether the prediction could see a line of the speech that "
              "starts in lowercase (the clue that it is prose):\n")
        print("| Line of speech | Lowercase start in view | Bits/char | vs same | Not in view | Bits/char | vs same |")
        print("|---|---|---|---|---|---|---|")
        for line in lines:
            r = by.get((line, "prose"))
            if r is not None:
                print(f"| {line} |" + cells(r["clue_in_view"]) + cells(r["no_clue"]))

    if swaps:
        shares = speaker_prose_shares(train_text)

        def who(names):
            return ", ".join(f"{n} ({shares[n][1] / shares[n][0]:.0%} of {shares[n][0]})" for n in names)

        def swap_cells(r):
            if r is None:
                return " | | | | |"
            return (f" {r['count']:,} | {r['newline']:.3f} | {r['newline_vs_own']:+.3f} ({r['newline_vs_stderr']:.3f}) | "
                    f"{r['line']:.3f} | {r['line_vs_own']:+.3f} ({r['line_vs_stderr']:.3f}) |")

    for path, window, prose_names, verse_names, rows_, left_out in swaps:
        by = {(r["name"], r["speeches"]): r for r in rows_}
        print(f"\n`{path}` the first line of every speech, re-scored with another speaker's name in place of the "
              f"real one ({window}-character window ending at the line's newline; {left_out:,} first lines left out "
              f"because a name would not fit next to them). Prose speakers, with the share of their training "
              f"speeches in prose: {who(prose_names)}. Verse speakers: {who(verse_names)}. \"vs own\" is the "
              "change from the real name, line by line, with its standard error; the last row is the average "
              "under the prose speakers' names minus the average under the verse speakers':\n")
        print("| Name | Verse lines | Newline bits | vs own | Line bits/char | vs own "
              "| Prose lines | Newline bits | vs own | Line bits/char | vs own |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for name in ["own name", *prose_names, *verse_names, "prose speakers - verse speakers"]:
            print(f"| {name} |" + swap_cells(by.get((name, "verse"))) + swap_cells(by.get((name, "prose"))))


if __name__ == "__main__":
    main()
