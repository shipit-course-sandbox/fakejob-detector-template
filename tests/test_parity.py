"""Python vs JavaScript parity: web/predict.js must give the same probabilities as scikit-learn.

Trains a small model, exports it exactly like src/export_model.py does, then runs
web/predict.js with Node on the same texts and compares the results.
Needs Node.js (preinstalled on GitHub's ubuntu-latest runners).
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from src.export_model import model_to_dict
from src.preprocess import tokenize
from src.train import build_model, load_data, split_data
from tests.test_model import DATA

ROOT = Path(__file__).resolve().parent.parent
PREDICT_JS = (ROOT / "web" / "predict.js").as_uri()
TOLERANCE = 1e-6

EDGE_CASES = [
    "",
    "<p></p>",
    "Work from home!!! Earn $$$ fast, no experience",
    "Senior Data Engineer <ul><li>Python</li><li>SQL</li></ul>",
    "Contact #EMAIL_0123abcd# or visit #URL_deadbeef#",
    "café naïve résumé — ünïcode 😀 text",
    "line one\nline two\ttabbed <a\nhref='x'>multi-line tag</a>",
]

NODE_SCRIPT = """
import { readFileSync } from "node:fs";
import { prepareModel, predict, tokenize } from "%s";
const model = prepareModel(JSON.parse(readFileSync(process.argv[1], "utf8")));
const texts = JSON.parse(readFileSync(process.argv[2], "utf8"));
console.log(JSON.stringify(texts.map((t) => ({ p: predict(model, t).probability, tokens: tokenize(t) }))));
"""


def find_node():
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI"):
            pytest.fail("Node.js is required for the parity test in CI")
        pytest.skip("Node.js not installed; parity test skipped locally")
    return node


def test_python_and_javascript_agree(tmp_path):
    node = find_node()
    texts, labels = load_data(DATA)
    x_train, x_test, y_train, _ = split_data(DATA, texts, labels)
    model = build_model({"C": 2.0, "max_features": 5000, "ngram_max": 2,
                         "class_weight": "balanced", "max_iter": 2000}).fit(x_train, y_train)

    samples = x_test[:40] + EDGE_CASES
    model_path = tmp_path / "model.json"
    texts_path = tmp_path / "texts.json"
    model_path.write_text(json.dumps(model_to_dict(model, "parity-test")), encoding="utf-8")
    texts_path.write_text(json.dumps(samples), encoding="utf-8")

    result = subprocess.run(
        [node, "--input-type=module", "-e", NODE_SCRIPT % PREDICT_JS, str(model_path), str(texts_path)],
        capture_output=True, text=True, check=True,
    )
    js = json.loads(result.stdout)
    py_proba = model.predict_proba(samples)[:, 1]

    for text, js_row, py_p in zip(samples, js, py_proba):
        assert js_row["tokens"] == tokenize(text), f"Tokenizers disagree on: {text[:60]!r}"
        assert abs(js_row["p"] - py_p) <= TOLERANCE, (
            f"Python {py_p:.9f} vs JS {js_row['p']:.9f} on: {text[:60]!r}")
