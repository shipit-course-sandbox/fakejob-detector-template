"""Train the fake-job-posting classifier and save it to artifacts/model.joblib.

Run from the repository root:
    python -m src.train
"""

import argparse
import csv
import time
from pathlib import Path

import joblib
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocess import tokenize

MODEL_PATH = Path("artifacts/model.joblib")


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data(data_cfg):
    """Read the CSV. Returns (texts, labels): one string per posting, 1 = fake, 0 = real."""
    texts, labels = [], []
    with open(data_cfg["path"], encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            texts.append(" ".join(row[field] for field in data_cfg["text_fields"]))
            labels.append(int(row[data_cfg["label"]]))
    return texts, labels


def split_data(data_cfg, texts, labels):
    """Same split every time (fixed seed), keeping the fake/real ratio in both parts."""
    return train_test_split(
        texts,
        labels,
        test_size=data_cfg["test_size"],
        stratify=labels,
        random_state=data_cfg["seed"],
    )


def build_model(model_cfg, seed=42):
    """TF-IDF features + logistic regression, in one scikit-learn Pipeline."""
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize,      # our own preprocessing (see src/preprocess.py)
        lowercase=False,         # tokenize() already lowercases
        token_pattern=None,      # not used because we pass a tokenizer
        ngram_range=(1, model_cfg["ngram_max"]),
        max_features=model_cfg["max_features"],
    )
    classifier = LogisticRegression(
        C=model_cfg["C"],
        class_weight=model_cfg["class_weight"],
        max_iter=model_cfg["max_iter"],
        # Solve to (almost) the exact optimum. With the default, looser tolerance the solver
        # stops early at a point that differs slightly between computers, which was enough
        # to flip one borderline test posting between two GitHub runs.
        tol=1e-8,
        random_state=seed,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def main():
    parser = argparse.ArgumentParser(description="Train the model.")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    texts, labels = load_data(cfg["data"])
    x_train, _, y_train, _ = split_data(cfg["data"], texts, labels)

    start = time.perf_counter()
    model = build_model(cfg["model"], seed=cfg["data"]["seed"])
    model.fit(x_train, y_train)
    seconds = time.perf_counter() - start

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    vocab = len(model.named_steps["tfidf"].vocabulary_)
    print(f"Trained on {len(x_train)} postings ({sum(y_train)} fake) in {seconds:.1f}s; "
          f"vocabulary: {vocab} terms. Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
