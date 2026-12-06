# PIXELIQ

**Image quality and defect detection with a locally run, frozen machine-learning model.**

Developed and maintained by **Balaka Mohhet**.

PIXELIQ analyses an uploaded image for six technical defects: blur, underexposure, overexposure, noise,
compression artifacts, and corruption or severe degradation. For each defect it reports a calibrated presence
probability and a separately predicted severity (none, mild, moderate, severe). It also gives an overall quality
class (acceptable, degraded, defective) with a 0–100 score, the measurements behind the result, per-tile
regional maps and a reliability status that says how closely the image resembles the training data. Results are
stored in a browsable history. All inference runs locally; no external AI or vision service is used.

[![Analysis result](docs/screenshots/desktop-result.png)](docs/screenshots/desktop-result.png)

> **New here? Start with the [reviewer guide](docs/reviewer-guide.md)**: what PIXELIQ does, how it works, how
> it was trained and evaluated, where it fails, and where every piece of evidence is.
>
> **What the accuracy figures mean.** The model was trained and tested on *synthetic* degradations of curated
> photographs, with test images from sources never seen in training. On that test split the six defect presence
> heads reach macro F1 0.947 and the quality classifier macro F1 0.914 ([Results](#results)). These figures do
> **not** establish accuracy on ordinary camera photos: 58 phone photographs have been collected but have **no
> human labels**, so no real-world accuracy is claimed
> ([docs/real-world-evaluation.md](docs/real-world-evaluation.md)).

[Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) ·
[Limitations](#limitations) · [Testing](#testing) · [Rebuilding the model](#rebuilding-the-model) ·
[Screenshots](#screenshots) · [Documentation](#documentation) · [Assessment brief coverage](#assessment-brief-coverage)

## Quick start

**Docker** (Docker Engine with the Compose plugin; on Windows, inside WSL2;
[docs/deployment.md](docs/deployment.md)):

```bash
docker compose up --build -d        # backend (FastAPI + frozen model) and frontend (nginx), with health checks
bash scripts/docker-smoke.sh        # optional end-to-end check: upload, history, errors, restart persistence
```

Open http://127.0.0.1:8080. History is kept in the `pixeliq-data` volume.

**Local development** (Python 3.11, Node.js 24; Windows PowerShell shown, on Linux or macOS use
`.venv/bin/python`; details and troubleshooting in [docs/development.md](docs/development.md)):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r ml/requirements.txt -r backend/requirements.txt
cd frontend; npm ci; cd ..
.venv\Scripts\python -m uvicorn pixeliq.main:create_app --factory --app-dir backend/src --host 127.0.0.1 --port 8000
# second terminal
cd frontend; node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173
```

Open http://127.0.0.1:5173 and drop a JPEG, PNG, WebP or BMP image (up to 15 MiB and 50 megapixels, at least
64 px per side). The CC0 images in [samples/](samples/) cover every defect, with the model's output for each,
mistakes included, in [samples/predictions.md](samples/predictions.md). The API documentation is at
http://127.0.0.1:8000/api/v1/docs; for example:

```bash
curl -F "file=@samples/images/02_blur.png" http://127.0.0.1:8000/api/v1/analyze       # 201 + result JSON
curl "http://127.0.0.1:8000/api/v1/analyses?limit=5&quality_class=DEGRADED"            # history, filtered
```

Every field and error code is described in [docs/api-contract.md](docs/api-contract.md).

## How it works

```
upload → size and format checks → strict decode → canonical image (long side ≤ 1024 px) → 60 measurements
       → presence heads (calibrated) + severity heads + quality classifier (frozen bundle)
       → agreement check, evidence, regional maps, reliability rule → SQLite → REST API → React UI
```

- **Measurements** (OpenCV, NumPy): sharpness, exposure, contrast, noise, JPEG blockiness, corruption and
  colour statistics, globally and per tile ([docs/feature-extraction.md](docs/feature-extraction.md)).
- **Models** (scikit-learn HistGradientBoosting, chosen over logistic regression, random forest and, later,
  ExtraTrees on grouped validation): one calibrated presence head with a frozen threshold and one severity head
  per defect, and a three-class quality classifier ([docs/model-training.md](docs/model-training.md)).
- **Honest outputs**: presence and severity are independent models and disagreements are shown, not resolved;
  severity is labelled uncalibrated; the reliability status is a rule against the training data, not a
  probability; each defect lists its known limitations.
- **Explanations**: the evidence measurements and per-image sensitivity on each defect card, regional maps, and
  a validation failure gallery ([docs/explanations.md](docs/explanations.md),
  [docs/regional-maps.md](docs/regional-maps.md)).

Architecture, module boundaries and the decision log: [docs/architecture.md](docs/architecture.md).

## Results

Locked **synthetic** test split: 998 images from 91 source photographs (63 photographers) never used for
training or model selection ([ml/reports/test_evaluation_2.md](ml/reports/test_evaluation_2.md)). The split had
been evaluated once before for the presence and quality heads; the report discloses this.

| Defect head | Positives | Precision | Recall | F1 | ROC-AUC | ECE | Severity QW κ |
|---|---|---|---|---|---|---|---|
| blur | 257 | 0.952 | 0.922 | 0.937 | 0.995 | 0.011 | 0.906 |
| underexposure | 186 | 0.979 | 0.984 | 0.981 | 1.000 | 0.008 | 0.974 |
| overexposure | 159 | 0.950 | 0.962 | 0.956 | 0.997 | 0.011 | 0.922 |
| noise | 243 | 0.953 | 0.914 | 0.933 | 0.994 | 0.015 | 0.922 |
| compression | 244 | 0.984 | 0.992 | 0.988 | 0.999 | 0.005 | 0.978 |
| corruption | 89 | 0.888 | 0.888 | 0.888 | 0.987 | 0.009 | 0.868 |

Overall quality (3 classes): accuracy 0.907, macro F1 0.914, top-label ECE 0.019. Severity is uncalibrated and
weaker at the mild level. Against one-measurement hand rules, the learned model raises validation presence
macro F1 from 0.767 to 0.942 ([ml/reports/rule_baseline.md](ml/reports/rule_baseline.md)). The 0–100 score is
the classifier's expected class, 100 × P(acceptable) + 50 × P(degraded); the weight 50 is a chosen spacing, so
the score is always shown with the class ([ml/reports/quality_score.md](ml/reports/quality_score.md)).

Where it is weak: the [failure gallery](ml/reports/failure_gallery.md), the
[distribution-shift stress test](ml/reports/stress_test.md), the
[readiness audit](ml/reports/readiness_audit.md) (motion-blur direction, colour saturation), the
[run on 58 unlabelled phone photographs](ml/reports/real_world_inference.md) and the
[localisation measurements](ml/reports/localization.md). Experiments that did not change the model:
[model families](ml/reports/model_family_experiment.md) and [relative tile flags](ml/reports/localization_relative.md).

## Limitations

- **Synthetic training data.** Accuracy on real camera defects has not been measured. The annotation tool and
  protocol for a human-labelled evaluation are ready ([docs/real-world-evaluation.md](docs/real-world-evaluation.md)
  §4); the labels are not.
- **Technical defects only.** No objects, semantic damage (scratches, dust, obstruction) or aesthetics.
  Stylistic choices (shallow depth of field, low-key lighting, film grain) can read as defects.
- **Training conditions.** Every training image was a 1024 px PNG; JPEG qualities 46–87, typical of messaging
  apps, were never seen and such uploads are marked `limited`. Screenshots and documents are outside the
  intended use.
- **Localisation is weak.** The regional "unusual" flags catch 0–42 % of synthetic local defects, though they
  almost never misplace one.
- **Operations.** No authentication or TLS; per-client rate limiting is available in nginx but off by default
  (`PIXELIQ_RATE_LIMIT`); one process with a bounded queue; measured on one machine
  ([docs/benchmark.md](docs/benchmark.md)). Not ready for untrusted networks.

The full list with evidence is in the [reviewer guide](docs/reviewer-guide.md#5-known-limitations-and-failure-cases).

## Testing

```bash
bash scripts/verify.sh     # ruff, mypy, pytest with coverage, frozen-artifact integrity, prettier, eslint,
                           # tsc, vitest and the frontend build (Git Bash or Linux)
```

The individual commands are in [docs/development.md](docs/development.md). `.github/workflows/ci.yml` runs the
same script and the Docker smoke test. **It has not run on GitHub Actions** (the repository has no remote); it
passes locally and in a clean Linux container on a fresh clone (`bash scripts/ci-local.sh`).

## Rebuilding the model

The application needs only the committed release in `ml/artifacts/release/`. Rebuilding the dataset, features
and model from the source list takes hours; the eight commands, and how every report is regenerated, are in
[docs/reproducibility.md](docs/reproducibility.md) §2. The locked test split has been used twice and further
use is refused unless declared ([docs/model-training.md](docs/model-training.md) §7).

## Screenshots

Taken by the headless browser check against the Docker deployment on a fresh database
([docs/benchmarks/docker-verification.md](docs/benchmarks/docker-verification.md), Run 8), using the licensed
images in `samples/` ([attribution](samples/ATTRIBUTION.md)).

| Batch with a rejected file | History with filters |
|---|---|
| [![Batch page](docs/screenshots/desktop-batch.png)](docs/screenshots/desktop-batch.png) | [![History](docs/screenshots/desktop-history.png)](docs/screenshots/desktop-history.png) |
| **Model page** | **Phone width (390 px)** |
| [![Model page](docs/screenshots/desktop-model.png)](docs/screenshots/desktop-model.png) | [![Phone](docs/screenshots/phone-saved-result.png)](docs/screenshots/phone-saved-result.png) |

## Documentation

| Document | Contents |
|---|---|
| [docs/reviewer-guide.md](docs/reviewer-guide.md) | **Start here**: overview, pipeline, data, evaluation, limitations, evidence map |
| [docs/development.md](docs/development.md) | Install, run, configuration, database, tests, troubleshooting |
| [docs/deployment.md](docs/deployment.md) | Docker Compose: containers, configuration (including rate limiting), data, verification |
| [docs/api-contract.md](docs/api-contract.md) | Endpoints, response fields with a real example, reliability rule, error codes |
| [docs/architecture.md](docs/architecture.md) | Pipeline, modules, uncertainty handling, security controls and gaps, decision log |
| [docs/model-card.md](docs/model-card.md) | Intended use, data, results and limitations of the frozen model |
| [docs/model-training.md](docs/model-training.md) | Targets, grouped CV, selection, thresholds, calibration, test-use history |
| [docs/dataset-engineering.md](docs/dataset-engineering.md) | Sources, licences, degradations, labels, splits, leakage controls |
| [docs/feature-extraction.md](docs/feature-extraction.md) | Every feature, its unit, schema and fingerprint |
| [docs/calibration-and-reliability.md](docs/calibration-and-reliability.md) | Calibration, reliability tables, stress test, limits of the out-of-distribution rule |
| [docs/explanations.md](docs/explanations.md), [docs/regional-maps.md](docs/regional-maps.md) | Evidence and sensitivity; regional maps and their thresholds |
| [docs/real-world-evaluation.md](docs/real-world-evaluation.md) | Real-world protocol, annotation tool, what remains to collect and label; exploratory AI-label check (§7); production run on 58 photos (§8) |
| [docs/reproducibility.md](docs/reproducibility.md) | What is pinned, regenerating every artifact and report, rebuilding the model |
| [docs/benchmark.md](docs/benchmark.md) | Benchmark method and results |
| [docs/assessment-traceability.md](docs/assessment-traceability.md) | Requirement → implementation → verification → evidence → limitation |
| [docs/implementation-roadmap.md](docs/implementation-roadmap.md), [docs/ml-strategy.md](docs/ml-strategy.md), [docs/quality-standards.md](docs/quality-standards.md) | Phases; ML strategy; integrity rules and definition of done |
| [ml/reports/](ml/reports/) | Generated dataset card, model selection, experiments and evaluation reports |

**Technology.** Python 3.11 with FastAPI, Pydantic, SQLAlchemy, NumPy, OpenCV, Pillow and scikit-learn 1.9.1;
React 19 with TypeScript, Vite, Tailwind CSS and TanStack Query; Docker Compose with nginx. Exact pins are in
`ml/requirements.txt`, `backend/requirements.txt` and `frontend/package-lock.json`.

## Assessment brief coverage

Every item of the original brief, with its evidence:
[docs/assessment-traceability.md](docs/assessment-traceability.md#original-brief-coverage).

| Brief section | Where | Status |
|---|---|---|
| §1–2 Acceptable / degraded / defective; blur, under- and overexposure, noise, corruption | quality classifier; presence and severity heads; strict decoder | PASS (synthetic evaluation) |
| §2 Potential visual defect | DEFECTIVE class, compression head, regional "unusual" flags | PARTIAL: technical defects only; no detector for scratches, dust or obstruction |
| §3 AI decision component, model selection explained | calibrated gradient-boosting heads on 60 features; `docs/model-training.md` | PASS |
| §4 Image analysis | `ml/features/` | PASS |
| §5 Backend: REST, validation, JSON, SQLite, history, error codes | `backend/` | PASS |
| §6 Frontend: upload, preview, score, issues, statistics, history, states, responsive | `frontend/` | PASS |
| §7 Result format | `quality`, `defects[]` | PASS |
| §8–9 Unseen-image evaluation, metrics, failure cases | [Results](#results) | PASS (synthetic data; real photos unlabelled) |
| §10 Explainability | evidence, sensitivity, regional maps | PASS |
| §11–12 Docker, env vars, health, model loading, submission items | `compose.yaml`, `docs/deployment.md` | PASS |
| §13 Optional: batch, calibration, versioning, tests, concurrency, monitoring | batch endpoint and page; calibrated heads; version and SHA-256 in every result; pytest and Vitest; bounded request queue; JSON logs and `/metrics` | PASS |
| §13 Optional: heatmaps / localisation | regional maps; `ml/reports/localization.md` | PASS (measured on synthetic local defects) |
| §13 Optional: CI/CD | `.github/workflows/ci.yml` | PARTIAL: not yet run on GitHub |
