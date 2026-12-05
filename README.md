# PIXELIQ

**AI-powered image quality and defect detection platform.**

PIXELIQ analyses an uploaded image and returns an explained quality assessment. It reports blur,
underexposure, overexposure, noise, compression artifacts, and corruption or severe degradation. Each finding
has a severity level and a confidence, and is backed by image statistics. The confidence is a presence
probability calibrated on synthetic validation data. Severity probabilities are not calibrated. It also returns an overall
quality score and a quality label. All inference runs locally. No external AI or vision APIs are used.

> **Project status: Phase 3 — models trained and evaluated.** The following are implemented and tested:
> - the reproducible dataset pipeline (Phase 1);
> - a deterministic 60-feature extraction engine (Phase 2);
> - leakage-safe training and model selection for defect presence, per-defect severity (0–3) and overall
>   quality, with a locked, ledgered test split (Phase 3 and its severity extension).
>
> On the **synthetic** test split, the released defect heads reach macro F1 0.947 and the quality classifier
> reaches macro F1 0.914. The severity heads reach a mean quadratic-weighted κ of 0.928 on a test split that was
> already used once for the other tasks ([docs/model-training.md](docs/model-training.md) §7). These figures do not establish
> real-world accuracy. There is no API or UI yet.

---

## How it works (planned)

```
upload → validation → safe decode → canonical 1024-px image → CV feature extraction
       → trained per-defect classifiers (calibrated) → decision + severity + uncertainty
       → quality score → explanation → SQLite → REST API → React UI
```

- **Measurements** (OpenCV/NumPy): sharpness, exposure, histogram, contrast, noise, blockiness, color,
  corruption, and regional statistics.
- **ML**: one ordinal classifier per defect (none / mild / moderate / severe). Candidates are logistic
  regression, Random Forest, XGBoost and HistGradientBoosting. They are compared against a threshold baseline,
  and the deployed model is the one with the best validation results.
- **Data**: clean source images degraded with known parameters. Train, validation and test splits are made by
  source image, so variants of one photo never appear in more than one split. A separate real-world test set
  measures generalization.
- **Honesty rules**: only ML outputs carry confidence values. Rule-based findings are labelled as rules.
  Low-confidence and out-of-distribution inputs are flagged as uncertain.

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Pipeline, modules, interfaces, security, deployment, decision log |
| [docs/implementation-roadmap.md](docs/implementation-roadmap.md) | Phases, time budget, exit criteria |
| [docs/dataset-engineering.md](docs/dataset-engineering.md) | **Implemented** dataset pipeline: sources, licences, degradation algorithms, severity bands, labels, metadata, splits, leakage controls, reproduction |
| [ml/reports/dataset_card.md](ml/reports/dataset_card.md) | Generated statistics of the current dataset build |
| [docs/feature-extraction.md](docs/feature-extraction.md) | **Implemented** feature engine: preprocessing, every feature's definition and unit, schema/versioning, validation findings, limitations |
| [docs/model-training.md](docs/model-training.md) | **Implemented** training: targets (presence, severity, quality), leakage controls, grouped CV, candidates, selection, thresholds, calibration, CV / validation / test results, test-use history, bundle interface, training-design audit, what can and cannot be detected |
| [ml/reports/model_selection.md](ml/reports/model_selection.md), [ml/reports/training_audit.md](ml/reports/training_audit.md) | Generated model-selection and training-design audit reports |
| [ml/reports/test_evaluation.md](ml/reports/test_evaluation.md), [ml/reports/test_evaluation_2.md](ml/reports/test_evaluation_2.md), [ml/reports/test_evaluations.jsonl](ml/reports/test_evaluations.jsonl) | Test evaluation 1 (presence and quality, historical), evaluation 2 (severity extension on the same, previously used split) and the append-only test-use ledger |
| [docs/ml-strategy.md](docs/ml-strategy.md) | Features, candidate models, selection, calibration, confidence policy, scoring |
| [docs/api-contract.md](docs/api-contract.md) | REST endpoints, response schema, error envelope |
| [docs/quality-standards.md](docs/quality-standards.md) | Integrity rules, code standards, testing, definition of done |
| [docs/assessment-traceability.md](docs/assessment-traceability.md) | Requirement → module → verification → category |

## Technology stack

Versions were checked against PyPI and npm on 2026-12-05 for compatibility with Python 3.11 and Node 24.
The lock files written in Phase 1 (pip) and Phase 5 (npm) will be the final record of installed versions.

**Backend / ML (Python 3.11)**

| Package | Target version | Note |
|---|---|---|
| fastapi | 0.165.2 | |
| uvicorn[standard] | 0.55.0 | |
| pydantic / pydantic-settings | 2.14.4 / 2.16.4 | |
| SQLAlchemy | 2.1.10 | |
| python-multipart | 0.0.34 | |
| numpy | 2.4.6 | 2.5.x requires Python ≥ 3.12 |
| opencv-python-headless | 4.14.0.94 | 5.x is a new major line, so the mature 4.x line is used |
| Pillow | 13.0.0 | |
| scikit-learn | 1.9.1 | |
| xgboost | 3.2.0 | 3.4.x requires Python ≥ 3.12 |
| joblib | 1.6.0 | |
| pandas | 3.1.2 | training/evaluation only (`[ml]` extra) |
| shap | 0.51.0 | optional (`[ml]` extra); 0.54 requires Python ≥ 3.12 |
| pytest / httpx | 9.2.0 / 0.29.0 | dev |
| ruff / mypy | 0.17.6 / 2.4.1 | dev |

**Frontend (Node 24.18, npm 11.16)**

| Package | Target version | Note |
|---|---|---|
| react / react-dom | 19.3.1 | |
| vite | 8.4.1 | |
| typescript | 6.0.3 | 7.0 is outside the range typescript-eslint 8.74 supports (< 6.1) |
| tailwindcss + @tailwindcss/vite | 4.3.5 | |
| recharts | 3.11.3 | |
| @tanstack/react-query | 5.108.5 | |
| react-router | 8.5.3 | |
| vitest / @testing-library/react | 5.1.2 / 16.3.3 | |
| @playwright/test | 1.65.2 | |
| eslint / typescript-eslint | 10.16.0 / 8.74.0 | |

**Deployment:** Docker + Docker Compose. Images: `python:3.11-slim`, `node:24-alpine` for the build, and
`nginx:alpine` to serve the frontend.

## Repository layout

See [docs/architecture.md §3](docs/architecture.md#3-repository-structure). In brief: `backend/` (FastAPI
package `pixeliq`), `frontend/` (React), `ml/` (dataset generation, training, evaluation, release model),
`sample_data/`, `docs/`.

## Getting started

Python 3.11, from the repository root (Windows PowerShell shown; use `.venv/bin/python` elsewhere):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r ml/requirements.txt
.venv\Scripts\python -m pytest            # dataset, feature-engine and training tests (synthetic fixtures)
```

Build the dataset (details and options in [docs/dataset-engineering.md §10](docs/dataset-engineering.md#10-reproduction-commands)):

```powershell
.venv\Scripts\python -m ml.scripts.acquire_commons --from-metadata ml/source_lists/wikimedia_commons_qi.jsonl
.venv\Scripts\python -m ml.scripts.prepare_dataset --source wikimedia_commons_qi=ml/datasets/source/wikimedia_commons_qi
.venv\Scripts\python -m ml.scripts.generate_degradations
.venv\Scripts\python -m ml.scripts.validate_dataset
.venv\Scripts\python -m ml.scripts.dataset_report
```

Extract features for every sample and validate them on the train split (details in
[docs/feature-extraction.md §6](docs/feature-extraction.md#6-running-extraction-and-tests)):

```powershell
.venv\Scripts\python -m ml.scripts.extract_features
.venv\Scripts\python -m ml.scripts.feature_report --split train
```

Train and select models, freeze the selected bundle, then evaluate it on the locked test split (details
in [docs/model-training.md §9](docs/model-training.md#9-artifacts-and-reproducibility)). Every test use is
recorded in `ml/reports/test_evaluations.jsonl`. The split has already been used twice, so evaluating a newly
trained bundle is refused unless `--extension "<reason>"` declares and discloses the re-use. Re-evaluating the
same bundle needs `--allow-repeat`.

```powershell
.venv\Scripts\python -m ml.scripts.train_models
.venv\Scripts\python -m ml.scripts.freeze_model --run ml\artifacts\runs\<run_id>
.venv\Scripts\python -m ml.scripts.evaluate_test
```

Generated data lives in `ml/datasets/` (git-ignored). Runtime configuration for the later application is
environment-based (`cp .env.example .env`).

## Limitations

Synthetic degradations do not fully represent real camera defects, and results on synthetic data are not
evidence of real-world accuracy. Source photographs are skewed toward well-exposed, community-reviewed
photography. "Potential visual defects" are limited to regional exposure, sharpness and color measurements;
PIXELIQ does not recognize semantic defects. See
[docs/dataset-engineering.md §11](docs/dataset-engineering.md#11-known-limitations) and
[docs/ml-strategy.md §12](docs/ml-strategy.md#12-what-will-not-be-claimed).
