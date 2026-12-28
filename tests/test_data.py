"""Tests for data loading, splitting, and batching."""

import pytest
import torch

from data import get_batch, load_data, load_dataset, pick_device, split_data, split_text


def test_split_text():
    text = "0123456789"
    train, val = split_text(text, train_frac=0.8)
    assert train == "01234567"
    assert val == "89"

    # Default train_frac is 0.9
    train, val = split_text(text)
    assert train == "012345678"
    assert val == "9"


def test_split_text_invalid_frac():
    text = "hello world"
    for frac in (-0.1, 0.0, 1.0, 1.5):
        with pytest.raises(ValueError, match="train_frac must be between 0 and 1"):
            split_text(text, train_frac=frac)


def test_split_text_empty_sequence():
    with pytest.raises(ValueError, match="text must not be empty"):
        split_text("")
    with pytest.raises(ValueError, match="text must not be empty"):
        split_text([])


def test_split_text_invalid_types():
    with pytest.raises(TypeError, match="text must not be None"):
        split_text(None)
    with pytest.raises(TypeError, match="text must be a sequence with a length"):
        split_text(12345)
    with pytest.raises(TypeError, match="train_frac must be a float"):
        split_text("hello world", train_frac="0.8")
    with pytest.raises(TypeError, match="train_frac must be a float"):
        split_text("hello world", train_frac=False)


def test_split_text_empty_split():
    with pytest.raises(ValueError, match="leaves one split empty"):
        split_text("a", train_frac=0.5)
    with pytest.raises(ValueError, match="leaves one split empty"):
        split_text("abcdef", train_frac=0.01)


def test_get_batch_shapes_and_device():
    data = torch.arange(100, dtype=torch.long)
    block_size = 8
    batch_size = 4
    x, y = get_batch(data, block_size=block_size, batch_size=batch_size, device="cpu")

    # Both x and y have shape (B, T)
    assert x.shape == (batch_size, block_size)
    assert y.shape == (batch_size, block_size)
    assert x.device.type == "cpu"
    assert y.device.type == "cpu"


def test_get_batch_target_offset():
    data = torch.arange(100, dtype=torch.long)
    block_size = 16
    batch_size = 8
    x, y = get_batch(data, block_size=block_size, batch_size=batch_size, device="cpu")

    # Targets are shifted right by 1 relative to inputs
    assert torch.equal(x[:, 1:], y[:, :-1])

    # Each sampled sequence matches contiguous elements from data
    for b in range(batch_size):
        start = int(x[b, 0].item())
        assert torch.equal(x[b], data[start : start + block_size])
        assert torch.equal(y[b], data[start + 1 : start + block_size + 1])


def test_get_batch_validation():
    data = torch.arange(20, dtype=torch.long)

    with pytest.raises(ValueError, match="batch_size must be positive"):
        get_batch(data, block_size=8, batch_size=0, device="cpu")

    with pytest.raises(ValueError, match="block_size must be positive"):
        get_batch(data, block_size=0, batch_size=4, device="cpu")

    with pytest.raises(ValueError, match="data length .* must be greater than block_size"):
        get_batch(data, block_size=20, batch_size=4, device="cpu")

    with pytest.raises(ValueError, match="data must be a 1D tensor"):
        get_batch(data.view(4, 5), block_size=2, batch_size=2, device="cpu")


def test_pick_device():
    assert pick_device("cpu") == "cpu"
    assert pick_device("custom") == "custom"
    assert pick_device("auto") in {"cpu", "cuda", "mps"}


def test_load_dataset_missing_custom_file():
    with pytest.raises(FileNotFoundError):
        load_dataset("nonexistent_dataset_file_12345.txt")


def test_load_dataset_invalid_path():
    with pytest.raises(TypeError, match="path must not be None"):
        load_dataset(None)
    with pytest.raises(ValueError, match="path must not be empty"):
        load_dataset("")
    with pytest.raises(ValueError, match="path must not be empty"):
        load_dataset("   ")


def test_load_dataset_directory(tmp_path):
    with pytest.raises(IsADirectoryError, match="path is a directory"):
        load_dataset(str(tmp_path))


def test_load_dataset_empty_file(tmp_path):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="dataset file is empty"):
        load_dataset(str(empty_file))


def test_load_dataset_reads_file(tmp_path):
    sample_file = tmp_path / "sample.txt"
    content = "First line\nSecond line\n"
    sample_file.write_text(content, encoding="utf-8")
    loaded = load_dataset(str(sample_file))
    assert loaded == content


def test_data_aliases(tmp_path):
    assert split_data is split_text
    assert load_data is load_dataset

    text = "0123456789"
    train, val = split_data(text, train_frac=0.8)
    assert train == "01234567"
    assert val == "89"

    sample_file = tmp_path / "sample_alias.txt"
    sample_file.write_text("some text", encoding="utf-8")
    assert load_data(str(sample_file)) == "some text"
