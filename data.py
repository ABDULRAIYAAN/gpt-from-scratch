"""Dataset loading and batching."""

import os
import urllib.request

import torch

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "input.txt")


def load_dataset(path: str = DEFAULT_PATH) -> str:
    """Read the training text, downloading Tiny Shakespeare if it is the default and missing."""
    if path is None:
        raise TypeError("path must not be None")
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or PathLike, got {type(path).__name__}")
    path_str = os.fspath(path)
    if not path_str.strip():
        raise ValueError("path must not be empty")
    if not os.path.exists(path_str):
        if path_str != DEFAULT_PATH:
            raise FileNotFoundError(f"dataset file not found: {path_str}")
        os.makedirs(os.path.dirname(path_str), exist_ok=True)
        print(f"Downloading Tiny Shakespeare to {path_str} ...")
        urllib.request.urlretrieve(DATA_URL, path_str)
    if os.path.isdir(path_str):
        raise IsADirectoryError(f"path is a directory, not a file: {path_str}")
    with open(path_str, "r", encoding="utf-8") as f:
        text = f.read()
    if len(text) == 0:
        raise ValueError(f"dataset file is empty: {path_str}")
    return text


def split_text(text: str, train_frac: float = 0.9) -> tuple[str, str]:
    """First train_frac of the characters for training, the rest for validation."""
    if text is None:
        raise TypeError("text must not be None")
    try:
        length = len(text)
    except TypeError:
        raise TypeError(f"text must be a sequence with a length, got {type(text).__name__}")
    if length == 0:
        raise ValueError("text must not be empty")
    if not isinstance(train_frac, (int, float)) or isinstance(train_frac, bool):
        raise TypeError(f"train_frac must be a float, got {type(train_frac).__name__}")
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must be between 0 and 1, got {train_frac}")
    n = int(train_frac * length)
    if n == 0 or n == length:
        raise ValueError(
            f"train_frac {train_frac} leaves one split empty for sequence of length {length}"
        )
    return text[:n], text[n:]


# Aliases for loading and splitting data
load_data = load_dataset
split_data = split_text


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    """Sample batch_size random chunks; targets are the inputs shifted one step right."""
    if data.ndim != 1:
        raise ValueError(f"data must be a 1D tensor, got {data.ndim}D")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if len(data) <= block_size:
        raise ValueError(
            f"data length ({len(data)}) must be greater than block_size ({block_size})"
        )
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def pick_device(choice: str = "auto") -> str:
    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
