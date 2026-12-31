import argparse
import pytest

from sample import main, parse_args, validate_args


def test_validate_args_valid_defaults():
    args = parse_args([])
    assert args.ckpt == "checkpoints/rope.pt"
    assert args.prompt == "\n"
    assert args.tokens == 500
    assert args.temperature == 1.0
    assert args.top_k is None
    assert args.top_p is None
    assert args.num_samples == 1
    assert args.kv_cache is False
    assert args.device == "auto"
    assert args.seed is None


def test_validate_args_custom_values():
    args = parse_args([
        "--ckpt", "checkpoints/ckpt.pt",
        "--prompt", "ROMEO:",
        "--tokens", "100",
        "--temperature", "0.8",
        "--top-k", "40",
        "--top-p", "0.9",
        "--num-samples", "2",
        "--kv-cache",
        "--device", "cpu",
        "--seed", "1337",
    ])
    assert args.ckpt == "checkpoints/ckpt.pt"
    assert args.prompt == "ROMEO:"
    assert args.tokens == 100
    assert args.temperature == 0.8
    assert args.top_k == 40
    assert args.top_p == 0.9
    assert args.num_samples == 2
    assert args.kv_cache is True
    assert args.device == "cpu"
    assert args.seed == 1337


def test_validate_args_errors():
    base = dict(
        ckpt="checkpoints/rope.pt",
        prompt="\n",
        tokens=10,
        temperature=1.0,
        top_k=None,
        top_p=None,
        num_samples=1,
        kv_cache=False,
        device="cpu",
        seed=None,
    )

    with pytest.raises(ValueError, match="temperature must be non-negative"):
        validate_args(argparse.Namespace(**{**base, "temperature": -0.1}))

    with pytest.raises(ValueError, match="tokens must be non-negative"):
        validate_args(argparse.Namespace(**{**base, "tokens": -1}))

    with pytest.raises(ValueError, match="num_samples must be at least 1"):
        validate_args(argparse.Namespace(**{**base, "num_samples": 0}))
    with pytest.raises(ValueError, match="num_samples must be at least 1"):
        validate_args(argparse.Namespace(**{**base, "num_samples": -2}))

    with pytest.raises(ValueError, match="top_k must be at least 1"):
        validate_args(argparse.Namespace(**{**base, "top_k": 0}))
    with pytest.raises(ValueError, match="top_k must be at least 1"):
        validate_args(argparse.Namespace(**{**base, "top_k": -5}))

    with pytest.raises(ValueError, match=r"top_p must be in \(0, 1\]"):
        validate_args(argparse.Namespace(**{**base, "top_p": 0.0}))
    with pytest.raises(ValueError, match=r"top_p must be in \(0, 1\]"):
        validate_args(argparse.Namespace(**{**base, "top_p": 1.5}))

    with pytest.raises(ValueError, match="seed must be non-negative"):
        validate_args(argparse.Namespace(**{**base, "seed": -1}))

    with pytest.raises(ValueError, match="checkpoint not found"):
        validate_args(argparse.Namespace(**{**base, "ckpt": "checkpoints/nonexistent.pt"}))


@pytest.mark.parametrize("argv,expected_msg", [
    (["--temperature", "-0.5"], "temperature must be non-negative"),
    (["--tokens", "-10"], "tokens must be non-negative"),
    (["--num-samples", "0"], "num_samples must be at least 1"),
    (["--top-k", "0"], "top_k must be at least 1"),
    (["--top-p", "1.2"], "top_p must be in (0, 1]"),
    (["--seed", "-1"], "seed must be non-negative"),
    (["--ckpt", "missing_checkpoint.pt"], "checkpoint not found"),
])
def test_parse_args_cli_errors(capsys, argv, expected_msg):
    with pytest.raises(SystemExit) as excinfo:
        parse_args(argv)
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert expected_msg in captured.err


def test_sample_main_e2e(capsys):
    main(["--tokens", "10", "--prompt", "ROMEO:", "--seed", "42"])
    out = capsys.readouterr().out
    assert "loaded checkpoint from step" in out
    text_part = out.split("\n\n", 1)[1]
    assert text_part.startswith("ROMEO:")
    # 6 prompt characters + 10 sampled tokens + print trailing newline
    assert len(text_part) == 17


def test_sample_main_num_samples_and_separator(capsys):
    main(["--tokens", "5", "--prompt", "A", "--num-samples", "2", "--seed", "42"])
    out = capsys.readouterr().out
    assert "-" * 40 in out
    samples = out.split("-" * 40)
    assert len(samples) == 2


def test_sample_main_greedy_kv_cache_consistency(capsys):
    main(["--tokens", "15", "--prompt", "KING:", "--temperature", "0"])
    out_nocache = capsys.readouterr().out.split("\n\n", 1)[1]

    main(["--tokens", "15", "--prompt", "KING:", "--temperature", "0", "--kv-cache"])
    out_cache = capsys.readouterr().out.split("\n\n", 1)[1]

    assert out_nocache == out_cache


def test_sample_main_seed_reproducibility(capsys):
    main(["--tokens", "15", "--prompt", "To be,", "--seed", "1234"])
    out1 = capsys.readouterr().out.split("\n\n", 1)[1]

    main(["--tokens", "15", "--prompt", "To be,", "--seed", "1234"])
    out2 = capsys.readouterr().out.split("\n\n", 1)[1]

    assert out1 == out2


def test_sample_main_ckpt_flag(capsys):
    main(["--ckpt", "checkpoints/ckpt.pt", "--tokens", "5", "--prompt", "H", "--seed", "42"])
    out = capsys.readouterr().out
    assert "loaded checkpoint from step" in out
    text_part = out.split("\n\n", 1)[1]
    assert text_part.startswith("H")
    assert len(text_part) == 7
