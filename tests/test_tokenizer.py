import os

import pytest
import torch

from tokenizer import (
    CHUNK_PATTERN,
    BPETokenizer,
    CharTokenizer,
    StreamDecoder,
    StreamingDecoder,
    load_tokenizer,
    merge_pair,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "checkpoints", "ckpt.pt")

TEXT = (
    "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
    "All:\nSpeak, speak.\n\nFirst Citizen:\nYou are all resolved rather to die than to famish?\n\n"
    "All:\nResolved. resolved.\n\nFirst Citizen:\nFirst, you know Caius Marcius is chief enemy to the people.\n"
)
ODD = "naïve café, 'tis o'er!  Ünïcödé 日本語 🙂\ttabs\r\n  2026 -- end   "


def test_merge_pair():
    assert merge_pair([1, 2, 1, 2, 2], (1, 2), 9) == [9, 9, 2]
    assert merge_pair([5, 5, 5], (5, 5), 7) == [7, 5]  # non-overlapping, left to right
    assert merge_pair([], (1, 2), 9) == []


@pytest.mark.parametrize("text", [TEXT, ODD, "", " ", "\n\n\n", "a"])
def test_chunks_cover_the_whole_text(text):
    assert "".join(CHUNK_PATTERN.findall(text)) == text


def test_bpe_round_trips_any_text():
    tok = BPETokenizer.train(TEXT, 300)
    for s in [TEXT, ODD, "", "zzz", "Speak, speak!"]:
        assert tok.decode(tok.encode(s)) == s
    assert all(0 <= i < tok.vocab_size for i in tok.encode(ODD))


def test_bpe_learns_frequent_pieces_and_compresses():
    tok = BPETokenizer.train(TEXT, 320)
    assert tok.vocab_size == 320
    pieces = {tok.vocab[i] for i in range(256, tok.vocab_size)}
    assert b" Citizen" in pieces or b"Citizen" in pieces
    assert len(tok.encode(TEXT)) < len(TEXT.encode("utf-8")) / 2


def test_bpe_first_merge_is_the_most_frequent_pair():
    tok = BPETokenizer.train("aaab aaab aaab", 257)
    assert tok.merges == [(ord("a"), ord("a"))]
    assert tok.encode("aaab") == [256, ord("a"), ord("b")]


def test_bpe_training_is_deterministic_and_stops_when_nothing_is_left():
    assert BPETokenizer.train(TEXT, 290).merges == BPETokenizer.train(TEXT, 290).merges
    tok = BPETokenizer.train("ab ab", 1000)  # only " ab" and "ab" can be built
    assert tok.vocab_size < 1000
    assert tok.encode("ab ab") == [tok.vocab.index(b"ab"), tok.vocab.index(b" ab")]


def test_bpe_encode_matches_training():
    # Encoding the training text must reproduce exactly what training built, merge by merge.
    tok = BPETokenizer.train(TEXT, 300)
    for chunk in set(CHUNK_PATTERN.findall(TEXT)):
        ids = list(chunk.encode("utf-8"))
        for i, pair in enumerate(tok.merges):
            ids = merge_pair(ids, pair, 256 + i)
        assert tok.encode(chunk) == ids, chunk


def test_bpe_never_merges_across_words():
    tok = BPETokenizer.train("the cat the cat the cat", 400)
    assert all(b"t t" not in piece and b"e c" not in piece for piece in tok.vocab)


@pytest.mark.parametrize("bad_vocab", [255, 100, 0, -1, -50])
def test_bpe_train_rejects_tiny_or_negative_vocab(bad_vocab):
    with pytest.raises(ValueError, match="vocab_size must be at least 256"):
        BPETokenizer.train(TEXT, bad_vocab)


@pytest.mark.parametrize("bad_text", [123, None, ["hello"], b"hello"])
def test_bpe_train_rejects_non_string_text(bad_text):
    with pytest.raises(TypeError, match="expected str for text"):
        BPETokenizer.train(bad_text, 300)


@pytest.mark.parametrize("bad_vocab", ["300", 300.5, None, True, False])
def test_bpe_train_rejects_non_integer_vocab(bad_vocab):
    with pytest.raises(TypeError, match="vocab_size must be int"):
        BPETokenizer.train(TEXT, bad_vocab)


@pytest.mark.parametrize("bad_verbose", [1, "true", None, 0])
def test_bpe_train_rejects_non_bool_verbose(bad_verbose):
    with pytest.raises(TypeError, match="expected bool for verbose"):
        BPETokenizer.train(TEXT, 260, verbose=bad_verbose)


def test_char_tokenizer_unchanged():
    tok = CharTokenizer.from_text(TEXT)
    assert tok.decode(tok.encode(TEXT)) == TEXT
    with pytest.raises(ValueError):
        tok.encode("~")


@pytest.mark.parametrize("bad_input", [123, None, ["a", "b"], b"hello"])
def test_char_tokenizer_encode_rejects_non_string(bad_input):
    tok = CharTokenizer.from_text(TEXT)
    with pytest.raises(TypeError, match="expected str"):
        tok.encode(bad_input)


def test_char_tokenizer_encode_unknown_chars():
    tok = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError, match="Characters not in vocabulary"):
        tok.encode("abcd")


@pytest.mark.parametrize("bad_ids", ["not a list", 123, None, {"a": 1}])
def test_char_tokenizer_decode_rejects_non_sequence(bad_ids):
    tok = CharTokenizer.from_text(TEXT)
    with pytest.raises(TypeError, match="expected list or tuple"):
        tok.decode(bad_ids)


@pytest.mark.parametrize("bad_elem", [1.5, "0", None, True, False])
def test_char_tokenizer_decode_rejects_non_integer_elements(bad_elem):
    tok = CharTokenizer.from_text(TEXT)
    with pytest.raises(TypeError, match="token id must be int"):
        tok.decode([bad_elem])


@pytest.mark.parametrize("bad_id", [-1, -100, 1000])
def test_char_tokenizer_decode_rejects_out_of_range(bad_id):
    tok = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError, match="out of range"):
        tok.decode([bad_id])


@pytest.mark.parametrize("bad_input", [123, None, ["a", "b"], b"hello"])
def test_bpe_tokenizer_encode_rejects_non_string(bad_input):
    tok = BPETokenizer.train(TEXT, 260)
    with pytest.raises(TypeError, match="expected str"):
        tok.encode(bad_input)


@pytest.mark.parametrize("bad_ids", ["not a list", 123, None, {"a": 1}])
def test_bpe_tokenizer_decode_rejects_non_sequence(bad_ids):
    tok = BPETokenizer.train(TEXT, 260)
    with pytest.raises(TypeError, match="expected list or tuple"):
        tok.decode(bad_ids)


@pytest.mark.parametrize("bad_elem", [1.5, "0", None, True, False])
def test_bpe_tokenizer_decode_rejects_non_integer_elements(bad_elem):
    tok = BPETokenizer.train(TEXT, 260)
    with pytest.raises(TypeError, match="token id must be int"):
        tok.decode([bad_elem])


@pytest.mark.parametrize("bad_id", [-1, -5, 260, 500])
def test_bpe_tokenizer_decode_rejects_out_of_range(bad_id):
    tok = BPETokenizer.train(TEXT, 260)
    with pytest.raises(ValueError, match="out of range"):
        tok.decode([bad_id])


def test_tokenizer_decode_accepts_tuples():
    char_tok = CharTokenizer.from_text("abc")
    assert char_tok.decode((0, 1, 2)) == "abc"
    bpe_tok = BPETokenizer.train("abc", 256)
    assert bpe_tok.decode(tuple(bpe_tok.encode("abc"))) == "abc"


def test_streaming_decoder_alias():
    assert StreamingDecoder is StreamDecoder


@pytest.mark.parametrize("bad_callable", ["str", 123, None, [1, 2]])
def test_stream_decoder_init_rejects_non_callable(bad_callable):
    with pytest.raises(TypeError, match="expected callable for to_bytes"):
        StreamDecoder(bad_callable)


@pytest.mark.parametrize("bad_vocab", ["64", 64.5, True, False])
def test_stream_decoder_init_rejects_non_int_vocab_size(bad_vocab):
    with pytest.raises(TypeError, match="vocab_size must be int"):
        StreamDecoder(lambda i: bytes([i]), vocab_size=bad_vocab)


def test_stream_decoder_init_rejects_negative_vocab_size():
    with pytest.raises(ValueError, match="vocab_size must be non-negative"):
        StreamDecoder(lambda i: bytes([i]), vocab_size=-1)


@pytest.mark.parametrize("bad_id", ["0", 1.5, None, True, False, [0]])
def test_stream_decoder_push_rejects_non_int_id(bad_id):
    dec = StreamDecoder(lambda i: bytes([i]), vocab_size=256)
    with pytest.raises(TypeError, match="token id must be int"):
        dec.push(bad_id)


@pytest.mark.parametrize("bad_id", [-1, -10, 256, 300])
def test_stream_decoder_push_rejects_out_of_range_with_vocab(bad_id):
    dec = StreamDecoder(lambda i: bytes([i]), vocab_size=256)
    with pytest.raises(ValueError, match="out of range"):
        dec.push(bad_id)


def test_stream_decoder_push_rejects_negative_id_without_vocab():
    dec = StreamDecoder(lambda i: bytes([i]))
    with pytest.raises(ValueError, match="token id must be non-negative"):
        dec.push(-1)


def test_stream_decoder_push_rejects_non_bytes_return():
    dec = StreamDecoder(lambda i: "not bytes")
    with pytest.raises(TypeError, match="to_bytes must return bytes"):
        dec.push(0)


def test_stream_decoder_incremental_utf8():
    # '日' is 3 bytes in UTF-8: 0xe6, 0x97, 0xa5
    dec = StreamDecoder(lambda i: bytes([i]))
    assert dec.push(0xE6) == ""
    assert dec.push(0x97) == ""
    assert dec.push(0xA5) == "日"
    assert dec.flush() == ""

    # Truncated sequence leaves a replacement character on flush
    dec = StreamDecoder(lambda i: bytes([i]))
    assert dec.push(0xE6) == ""
    assert dec.flush() == "\ufffd"


def test_char_tokenizer_decoder_validation():
    tok = CharTokenizer.from_text("abc")
    dec = tok.decoder()
    assert dec.push(0) == "a"
    assert dec.push(1) == "b"
    assert dec.flush() == ""
    with pytest.raises(TypeError, match="token id must be int"):
        dec.push("a")
    with pytest.raises(ValueError, match="out of range"):
        dec.push(-1)
    with pytest.raises(ValueError, match="out of range"):
        dec.push(3)


def test_bpe_tokenizer_decoder_validation():
    tok = BPETokenizer.train(TEXT, 260)
    dec = tok.decoder()
    ids = tok.encode("First")
    streamed = "".join(dec.push(i) for i in ids) + dec.flush()
    assert streamed == "First"
    with pytest.raises(TypeError, match="token id must be int"):
        dec.push(True)
    with pytest.raises(ValueError, match="out of range"):
        dec.push(-1)
    with pytest.raises(ValueError, match="out of range"):
        dec.push(260)


def test_load_tokenizer_from_state():
    bpe = BPETokenizer.train(TEXT, 280)
    again = load_tokenizer({"tokenizer": bpe.state()})
    assert isinstance(again, BPETokenizer) and again.encode(ODD) == bpe.encode(ODD)
    char = CharTokenizer.from_text(TEXT)
    assert load_tokenizer({"tokenizer": char.state()}).chars == char.chars
    assert load_tokenizer({"chars": char.chars}).chars == char.chars  # older checkpoints


@pytest.mark.skipif(not os.path.exists(CKPT), reason="trained checkpoint not present")
def test_committed_checkpoint_tokenizer():
    ckpt = torch.load(CKPT, map_location="cpu")
    tok = load_tokenizer(ckpt)
    assert isinstance(tok, CharTokenizer) and tok.vocab_size == 65
