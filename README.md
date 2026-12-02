# Fake Job Posting Detector

[![CI](https://github.com/shipit-course-sandbox/fakejob-detector-template/actions/workflows/ci.yml/badge.svg)](https://github.com/shipit-course-sandbox/fakejob-detector-template/actions/workflows/ci.yml)
[![CD](https://github.com/shipit-course-sandbox/fakejob-detector-template/actions/workflows/cd.yml/badge.svg)](https://github.com/shipit-course-sandbox/fakejob-detector-template/actions/workflows/cd.yml)

A small machine-learning project that flags job postings that look fraudulent.
Paste a posting into the **live app** (GitHub Pages) and get a probability, plus the words that pushed the model toward "fake" or "real".

- **Model:** TF-IDF (single words + word pairs) + logistic regression with balanced class weights.
- **Data:** `data/jobs_sample.csv`, a 4,000-row stratified sample of the EMSCAD "Real or Fake Job Posting" dataset (~5 % fake), with text fields shortened.
- **Headline metric:** F1 on the *fake* class. Accuracy is misleading here: always answering "real" already scores ~95 %.

## Team

- Alex (ML engineer)

## Project layout

| Path | What it is |
|---|---|
| `config.yaml` | All settings: data, model hyperparameters, report, quality gate |
| `src/preprocess.py` | Text → tokens (strip HTML, ASCII letters/digits, lowercase) |
| `src/train.py` | Trains the model → `artifacts/model.joblib` |
| `src/evaluate.py` | Test-set metrics → `metrics.json`, `confusion_matrix.png`, `report.md`; `--gate` checks the quality gate |
| `src/export_model.py` | Exports `model.json` for the web app |
| `web/` | The static web app; `predict.js` re-implements preprocessing + scoring in JavaScript |
| `tests/` | `pytest` tests, including a Python-vs-JavaScript parity test |
| `.github/workflows/` | `ci.yml` (tests, metrics comment, quality gate), `cd.yml` (deploy to Pages), `release.yml` (release on `v*` tags) |

## Run it locally

Needs Python 3.12+ (3.13 is what CI uses) and, for the parity test, Node.js.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                 # tests
python -m src.train              # train
python -m src.evaluate           # metrics.json, confusion_matrix.png, report.md
python -m src.evaluate --gate    # quality gate
python -m src.export_model --out web/model.json
python -m http.server --directory web 8000   # open http://localhost:8000
```

Commands use `python -m …` from the repository root so that `src` and `tests` import correctly.

## How CI/CD works

1. **Pull request → CI:** tests, train, evaluate, then a comment with the metrics table on the PR, then the **quality gate**: the job fails if F1 (fake) < `quality_gate.min_f1`.
2. **Merge to `main` → CD:** train, export `model.json`, deploy `web/` to GitHub Pages.
3. **Tag `v*` → Release:** a GitHub Release with `model.json` and `metrics.json` attached.
4. **Rollback:** Actions → CD → *Run workflow* → enter an older tag (e.g. `v1.0`).
