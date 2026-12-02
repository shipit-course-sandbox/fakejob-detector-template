"""Export the trained model to model.json for the web app (web/predict.js).

model.json holds everything JavaScript needs to reproduce the Python prediction:
the vocabulary, the IDF weight of each term, the logistic-regression coefficients
and intercept, plus the model version and its test metrics (shown in the app footer).

Run from the repository root, after training and evaluating:
    python -m src.export_model                     # writes model.json
    python -m src.export_model --out web/model.json --version v1.0
"""

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib

from src.evaluate import METRICS_PATH
from src.train import MODEL_PATH

FORMAT = 1  # bump if the structure of model.json changes


def git_version():
    """e.g. 'v1.0' on a tag, 'v1.0-3-gabc1234' after it, or a short SHA if no tags exist."""
    try:
        return subprocess.run(
            ["git", "describe", "--tags", "--always"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "dev"


def model_to_dict(model, version, metrics=None):
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["clf"]

    # Order terms by their column index so terms[i], idf[i] and coef[i] line up.
    terms = [None] * len(vectorizer.vocabulary_)
    for term, index in vectorizer.vocabulary_.items():
        terms[index] = term

    return {
        "format": FORMAT,
        "version": version,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preprocessing": {
            "tag_regex": "<[^>]*>",
            "token_regex": "[A-Za-z0-9]+",
            "lowercase": "ascii",
            "ngram_range": list(vectorizer.ngram_range),
            "norm": vectorizer.norm,
        },
        "terms": terms,
        # Python floats are written with full precision, so JS gets the exact same numbers.
        "idf": [float(x) for x in vectorizer.idf_],
        "coef": [float(x) for x in classifier.coef_[0]],
        "intercept": float(classifier.intercept_[0]),
        "metrics": metrics or {},
    }


def main():
    parser = argparse.ArgumentParser(description="Export model.json for the web app.")
    parser.add_argument("--out", default="model.json")
    parser.add_argument("--version", default=os.environ.get("MODEL_VERSION") or None)
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)
    metrics = None
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    data = model_to_dict(model, args.version or git_version(), metrics)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {out} (version {data['version']}, {len(data['terms'])} terms, "
          f"{out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
