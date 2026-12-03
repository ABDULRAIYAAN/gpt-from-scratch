"""Top-p in the browser engine (web/engine.js), the demo page and the Gradio app.

The engine has to keep exactly the tokens top_p_filter in model.py keeps, only ever pick
those, and with top-p off draw exactly as it did before top-p existed, so the demo's
behaviour doesn't change for anyone who leaves the new slider alone.
"""

import json
import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

import app
from export_web import weights_blob
from model import GPT, GPTConfig, top_p_filter
from tokenizer import CharTokenizer, load_tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CKPT = os.path.join(ROOT, "checkpoints", "ckpt.pt")
TEMPLATE = open(os.path.join(ROOT, "web", "template.html"), encoding="utf-8").read()

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
needs_ckpt = pytest.mark.skipif(not os.path.exists(CKPT), reason="trained checkpoint not present")


def run_sampler(job, tmp_path):
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    out = subprocess.run(["node", os.path.join(HERE, "run_sampler.js"), str(path)],
                         check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def masks(cases, tmp_path):
    """nucleusMask from engine.js for each (probabilities, top_p), as lists of kept ids."""
    res = run_sampler({"masks": [{"p": p, "topP": t} for p, t in cases]}, tmp_path)
    return [[i for i, k in enumerate(m) if k] for m in res["masks"]]


@needs_node
def test_mask_on_hand_picked_probabilities(tmp_path):
    probs = [0.05, 0.5, 0.15, 0.3]  # ranked: 1 (0.5), 3 (0.3), 2 (0.15), 0 (0.05)
    cases = [(probs, 0.3), (probs, 0.5), (probs, 0.6), (probs, 0.8), (probs, 0.9), (probs, 0.96), (probs, 1.0),
             (probs, 1e-6),                          # the top token survives any top-p
             ([0.25] * 4, 0.5),                      # ties go to the lowest id
             ([1, 10, 3, 6], 0.5)]                   # unnormalised scores work the same
    assert masks(cases, tmp_path) == [[1], [1], [1, 3], [1, 3], [1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3],
                                      [1], [0, 1], [1]]


@needs_node
def test_mask_matches_top_p_filter(tmp_path):
    """On random logits the engine keeps exactly the tokens model.py's top_p_filter keeps."""
    g = torch.Generator().manual_seed(0)
    cases, expected = [], []
    for row in range(60):
        V = [65, 65, 300, 7][row % 4]
        logits = torch.randn(1, V, generator=g, dtype=torch.float64) * (0.5 + row / 15)
        for top_p in (0.1, 0.5, 0.8, 0.9, 0.95, 0.99):
            probs = torch.softmax(logits, -1)[0]
            cases.append((probs.tolist(), top_p))
            expected.append(torch.nonzero(top_p_filter(logits, top_p)[0] > float("-inf")).flatten().tolist())
    got = masks(cases, tmp_path)
    assert got == expected
    assert len({len(k) for k in got}) > 20  # the number kept really varied


@needs_node
def test_bad_top_p_is_refused(tmp_path):
    errors = run_sampler({"badTopP": [0, -0.5, 1.5, "x", None, 0.5, 1]}, tmp_path)["errors"]
    assert all(e and "top-p must be in (0, 1]" in e for e in errors[:5])
    assert errors[5:] == [None, None]


def committed_blob():
    ckpt = torch.load(CKPT, map_location="cpu")
    model = GPT(GPTConfig(**ckpt["model_config"])).eval()
    model.load_state_dict(ckpt["model"])
    tok = load_tokenizer(ckpt)
    return weights_blob(model, tok.state(), ckpt["step"], ckpt["val_loss"]), tok


def inverse_cdf(probs, u):
    """The id a draw u in [0, 1) lands on, plus how close u was to a boundary between ids."""
    cum = np.cumsum(np.asarray(probs, dtype=np.float64))
    i = int(np.searchsorted(cum, u * cum[-1]))
    edges = cum[max(i - 1, 0): i + 1] / cum[-1]
    return i, float(np.min(np.abs(edges - u)))


def check_steps(steps, top_p):
    """Every pick is the inverse-CDF pick of its draw on the probabilities shown for that step."""
    for s in steps:
        raw, shown = np.array(s["raw"]), np.array(s["shown"])
        assert abs(shown.sum() - 1) < 1e-5
        if top_p is not None:
            # shown is raw cut to the nucleus and renormalised
            keep = torch.nonzero(top_p_filter(torch.log(torch.tensor(raw, dtype=torch.float64))[None], top_p)[0]
                                 > float("-inf")).flatten().tolist()
            assert sorted(np.nonzero(shown)[0].tolist()) == keep
            np.testing.assert_allclose(shown[keep], raw[keep] / raw[keep].sum(), rtol=1e-5, atol=1e-7)
        assert shown[s["id"]] > 0  # never a token outside the nucleus
        want, margin = inverse_cdf(shown, s["u"])
        if margin > 1e-6:  # a draw right on a boundary could go either way in float32
            assert s["id"] == want


@needs_node
@needs_ckpt
def test_engine_samples_from_the_nucleus(tmp_path):
    """On the committed model, seeded runs at several settings pick only from the nucleus."""
    blob, tok = committed_blob()
    prompt = tok.encode("ROMEO:\n")
    runs = [{"prompt": prompt, "temperature": t, "topP": p, "seed": seed, "n": 90}  # 90 tokens fill the window
            for seed, (t, p) in enumerate([(1.0, 0.9), (0.8, 0.9), (1.0, 0.5), (1.2, 0.95)])]
    res = run_sampler({"blob": blob, "runs": runs}, tmp_path)
    sizes = []
    for run, out in zip(runs, res["runs"]):
        check_steps(out["steps"], run["topP"])
        assert out["same"]  # generator({topP}) writes the same ids as session.pick(..., topP)
        sizes += [int(np.count_nonzero(s["shown"])) for s in out["steps"]]
    assert min(sizes) == 1 and max(sizes) > 5  # sometimes one character survives, sometimes many


@needs_node
@needs_ckpt
def test_engine_without_top_p_draws_as_before(tmp_path):
    """Leaving top-p out, or setting it to 1, gives the same draws as plain inverse-CDF sampling."""
    blob, tok = committed_blob()
    prompt = tok.encode("ROMEO:\n")
    runs = [{"prompt": prompt, "temperature": 0.8, "topP": p, "seed": 7, "n": 100} for p in (None, 1)]
    a, b = run_sampler({"blob": blob, "runs": runs}, tmp_path)["runs"]
    assert [s["id"] for s in a["steps"]] == [s["id"] for s in b["steps"]]
    assert [s["u"] for s in a["steps"]] == [s["u"] for s in b["steps"]]  # one draw per token either way
    for out in (a, b):
        assert out["same"]
        assert all(s["shown"] == s["raw"] for s in out["steps"])
        check_steps(out["steps"], None)


def test_page_has_a_top_p_control_that_starts_off():
    assert '<input type="range" id="top-p" min="0.5" max="1" step="0.05" value="1">' in TEMPLATE
    assert '<output id="top-p-out" for="top-p">{{off}}</output>' in TEMPLATE  # "off" in the page's language
    # every draw the page makes passes the slider's value, and nothing else calls pick()
    assert TEMPLATE.count("sess.pick(") == TEMPLATE.count("sess.pick(temperature(), 0, Math.random, topP())") == 2


@needs_ckpt
def test_published_page_ships_the_top_p_engine():
    """docs/index.html was rebuilt from the current engine and template."""
    page = open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8").read()
    engine = open(os.path.join(ROOT, "web", "engine.js"), encoding="utf-8").read()
    assert engine in page
    assert 'id="top-p"' in page


def test_app_slider_value():
    assert app.slider_top_p(1.0) is None
    assert app.slider_top_p(0.9) == 0.9


@needs_ckpt
def test_app_passes_top_p_to_generate():
    model, tok = app.load(CKPT)
    torch.manual_seed(3)
    *_, final = app.write(model, tok, "ROMEO:\n", 120, 0.8, 0.9)

    torch.manual_seed(3)
    idx = torch.tensor([tok.encode("ROMEO:\n")], dtype=torch.long)
    for _ in range(120):
        idx = model.generate(idx, 1, temperature=0.8, top_p=0.9)
    assert final == tok.decode(idx[0].tolist())

    torch.manual_seed(3)
    *_, plain = app.write(model, tok, "ROMEO:\n", 120, 0.8)
    assert plain != final  # the setting really reached the sampler
