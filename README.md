# PIXELIQ

**Image quality and defect detection with a locally run, frozen machine-learning model.**

PIXELIQ analyses an uploaded image for six technical defects: blur, underexposure, overexposure, noise,
compression artifacts, and corruption or severe degradation. For each defect it reports a calibrated presence
probability and a separately predicted severity level (none, mild, moderate, severe). It also gives an
overall quality class (acceptable, degraded, defective) with a 0–100 quality score (100 × the calibrated
probability of *acceptable*; a model output, not a perceptual rating), the image measurements behind the
result, and a reliability status that says how closely the image resembles the training data. Results are stored and can
be browsed in a history. All inference runs on the server; no external AI or vision service is used.

> **Project status: application complete, real-world evaluation pending.** A FastAPI backend serves the frozen
> Phase 3 model with SQLite history. A React frontend provides single and batch upload, results with
> regional maps and per-image sensitivity, history and a model page. The application is deployed with Docker
> Compose (verified from a clean clone). Earlier phases: a reproducible dataset pipeline (Phase 1), a
> deterministic 60-feature extraction engine (Phase 2), and trained, calibrated and evaluated models
> (Phase 3). Status of every requirement: [docs/assessment-traceability.md](docs/assessment-traceability.md).
>
> On the **synthetic** test split, the released defect presence heads reach macro F1 0.947 and the quality
> classifier macro F1 0.914; the severity heads reach a mean quadratic-weighted κ of 0.928 on a test split that
> had already been used once ([docs/model-training.md](docs/model-training.md) §7). **These figures do not
> establish real-world accuracy.** 58 real phone photographs have been collected but not yet labelled by people;
> an exploratory check against AI-generated labels exists and is not a substitute
> ([docs/real-world-evaluation.md](docs/real-world-evaluation.md) §7).

---

## How it works

```
upload → size and format checks → strict decode → canonical image (long side ≤ 1024 px) → 60 measurements
       → presence heads (calibrated) + severity heads + quality classifier (frozen bundle)
       → agreement check, evidence, reliability rule → SQLite → REST API → React UI
```

- **Measurements** (OpenCV and NumPy): sharpness, exposure and histogram, contrast, noise, JPEG blockiness,
  corruption and colour statistics, globally and per tile ([docs/feature-extraction.md](docs/feature-extraction.md)).
- **Models** (scikit-learn HistGradientBoosting): one presence head per defect with a calibrator and a frozen
  threshold, one severity head per defect, and a three-class quality classifier
  ([docs/model-training.md](docs/model-training.md)).
- **Honesty rules**: presence and severity are independent models. When they disagree, both answers are shown
  with a "models disagree" notice and neither is changed. Severity scores are labelled as uncalibrated.
  Measurements carry no confidence. The reliability status is a rule against the training data, not a
  probability. Each defect lists its known limitations.
- **Explanations**: each defect card shows the head's evidence measurements and how this image's probability
  changes when they are set to typical defect-free values (a model response, not a cause). A failure gallery
  of the validation split lists false positives, false negatives and uncertain cases
  ([docs/explanations.md](docs/explanations.md)).
- **Batch analysis**: up to 10 images per request (`POST /api/v1/analyze/batch` and the Batch page). Each file
  is analysed and stored on its own, and a failed file does not stop the others.
- **Regional maps**: per-tile sharpness, brightness, clipping and noise on a 4 × 4 grid, shaded over the image,
  with tiles beyond clean-training thresholds marked "unusual". Measurements only, not a learned localisation
  ([docs/regional-maps.md](docs/regional-maps.md)).

## Run with Docker

Requirements: Docker Engine with the Compose plugin (on Windows, inside WSL2). Details:
[docs/deployment.md](docs/deployment.md).

```bash
docker compose up --build -d        # backend (FastAPI + frozen model) and frontend (nginx) with health checks
bash scripts/docker-smoke.sh        # optional end-to-end check: upload, history, errors, restart persistence
```

Open http://127.0.0.1:8080. History is kept in the `pixeliq-data` volume across restarts.

## Screenshots

Taken by the headless browser check against the Docker deployment (`docs/benchmarks/docker-verification.md`
Run 4). The images are the licensed samples in `samples/` ([attribution](samples/ATTRIBUTION.md)).

| Result: calibrated presence, uncalibrated severity, reliability, regional maps | Batch with a rejected file |
|---|---|
| [![Analysis result](docs/screenshots/desktop-result.png)](docs/screenshots/desktop-result.png) | [![Batch page](docs/screenshots/desktop-batch.png)](docs/screenshots/desktop-batch.png) |
| **History with filters** | **Phone width (390 px)** |
| [![History](docs/screenshots/desktop-history.png)](docs/screenshots/desktop-history.png) | [![Phone](docs/screenshots/phone-saved-result.png)](docs/screenshots/phone-saved-result.png) |

More in [docs/screenshots/](docs/screenshots/): the saved result, the model page, an upload error and the
analyse page on a phone.

## Quick start (local development)

Requirements: Python 3.11, Node.js 24. Windows PowerShell shown; on Linux or macOS use `.venv/bin/python`.
Full details, configuration and troubleshooting: [docs/development.md](docs/development.md).

```powershell
# 1. Install (repository root)
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r ml/requirements.txt -r backend/requirements.txt
cd frontend; npm ci; cd ..

# 2. Backend, from the repository root (terminal 1)
.venv\Scripts\python -m uvicorn pixeliq.main:create_app --factory --app-dir backend/src --host 127.0.0.1 --port 8000

# 3. Frontend (terminal 2)
cd frontend
node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173
```

Open http://127.0.0.1:5173, drop a JPEG, PNG, WebP or BMP image (up to 15 MiB and 50 megapixels, at least
64 px per side), and select *Analyse image*. The CC0 images in [samples/](samples/) cover every defect. The result is stored in `data/pixeliq.db` and listed under
*History*. The API documentation is at http://127.0.0.1:8000/api/v1/docs.

`npm run dev`, `npm test` and the other npm scripts run the same commands. They are shown here as direct
`node` calls because npm scripts fail on machines with a broken `node_modules` in a parent folder
([docs/development.md](docs/development.md) §8).

### Checks

```powershell
.venv\Scripts\python -m pytest            # ML and backend tests (backend tests use the real frozen model)
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m mypy

cd frontend
node node_modules/typescript/bin/tsc -b --noEmit
node node_modules/eslint/bin/eslint.js .
node node_modules/prettier/bin/prettier.cjs --check .
node node_modules/vitest/vitest.mjs run
```

**All checks at once** (Git Bash or Linux): `bash scripts/verify.sh` runs the Python and frontend checks
above, the tests with coverage, the frontend build and the integrity checks of the frozen model and feature
engine. `.github/workflows/ci.yml` runs the same script, then the Docker smoke test.

## Documentation

| Document | Contents |
|---|---|
| [docs/development.md](docs/development.md) | Install, run, configuration, model artifacts, database, tests, troubleshooting |
| [docs/api-contract.md](docs/api-contract.md) | Endpoints, response fields with a real example, reliability rule, error codes |
| [docs/architecture.md](docs/architecture.md) | Pipeline, modules, output kinds, uncertainty handling, security controls and gaps, decision log |
| [docs/model-card.md](docs/model-card.md) | Intended use, data, evaluation results and limitations of the frozen model |
| [docs/deployment.md](docs/deployment.md) | Docker Compose: containers, configuration, data, logs and metrics, verification |
| [docs/reproducibility.md](docs/reproducibility.md) | What is pinned, how to regenerate each artifact and report, `scripts/verify.sh`, CI |
| [docs/real-world-evaluation.md](docs/real-world-evaluation.md) | Protocol, annotation template and script for a real-world evaluation (not yet performed: 58 photos await human labels; §7 has an exploratory AI-label check) |
| [docs/calibration-and-reliability.md](docs/calibration-and-reliability.md) | What is calibrated, reliability tables, distribution-shift stress test and the limits of the out-of-distribution rule |
| [docs/explanations.md](docs/explanations.md) | Evidence, per-image sensitivity and the validation failure gallery |
| [docs/regional-maps.md](docs/regional-maps.md) | Regional measurement maps, "unusual region" thresholds and how often they fire |
| [docs/benchmark.md](docs/benchmark.md) | Benchmark method, environment and measured results |
| [docs/implementation-roadmap.md](docs/implementation-roadmap.md) | Phases and status |
| [docs/assessment-traceability.md](docs/assessment-traceability.md) | Requirement → implementation → verification → evidence → limitation, with final status |
| [docs/dataset-engineering.md](docs/dataset-engineering.md) | Dataset pipeline: sources, licences, degradations, labels, splits, leakage controls |
| [docs/feature-extraction.md](docs/feature-extraction.md) | Every feature's definition and unit, schema and fingerprint, validation |
| [docs/model-training.md](docs/model-training.md) | Targets, grouped CV, selection, thresholds, calibration, results, test-use history |
| [docs/ml-strategy.md](docs/ml-strategy.md), [docs/quality-standards.md](docs/quality-standards.md) | ML strategy; integrity rules and definition of done |
| [ml/reports/](ml/reports/) | Generated dataset card, model selection, training audit and test evaluation reports |

## Technology

**Backend / ML** (Python 3.11; exact pins in `ml/requirements.txt` and `backend/requirements.txt`): FastAPI
0.165.2, uvicorn 0.55.0, Pydantic 2.14.4 and pydantic-settings 2.16.4, SQLAlchemy 2.1.10, python-multipart
0.0.34, NumPy 2.4.6, OpenCV 4.14 (headless), Pillow 13.0.0, scikit-learn 1.9.1; pytest, ruff and mypy for
checks; httpx2 2.18.0 for the FastAPI test client.

**Frontend** (Node 24.18, npm 11.16; exact versions in `frontend/package-lock.json`): React 19.3.1, React
Router 8.5.3, TanStack Query 5.108.5, Vite 8.4.1, TypeScript 6.0.3, Tailwind CSS 4.3.5, Vitest 5.1.2 with
Testing Library, ESLint 10.16.0 with typescript-eslint 8.74.0, Prettier 3.10.2.

**Deployment**: Docker Compose. The backend image is `python:3.11-slim`, non-root, with a read-only root
filesystem. The frontend is a Node build served by unprivileged nginx, which also forwards the API. Both have
health checks. History is kept in a named volume, and the model is mounted read-only
([docs/deployment.md](docs/deployment.md)).

## Rebuilding the model

The application only needs the committed release in `ml/artifacts/release/`. To rebuild the dataset,
features and model (hours of computation; details in the linked documents):

```powershell
.venv\Scripts\python -m ml.scripts.acquire_commons --from-metadata ml/source_lists/wikimedia_commons_qi.jsonl
.venv\Scripts\python -m ml.scripts.prepare_dataset --source wikimedia_commons_qi=ml/datasets/source/wikimedia_commons_qi
.venv\Scripts\python -m ml.scripts.generate_degradations
.venv\Scripts\python -m ml.scripts.validate_dataset
.venv\Scripts\python -m ml.scripts.extract_features
.venv\Scripts\python -m ml.scripts.train_models
.venv\Scripts\python -m ml.scripts.freeze_model --run ml\artifacts\runs\<run_id>
.venv\Scripts\python -m ml.scripts.build_feature_reference
```

Every use of the locked test split is recorded in `ml/reports/test_evaluations.jsonl`. The split has been
used twice, so evaluating a new bundle (`ml.scripts.evaluate_test`) is refused unless a declared extension
discloses the re-use ([docs/model-training.md](docs/model-training.md) §7).

## Limitations

- **Synthetic training data.** The models learned synthetic degradations of curated, well-exposed photographs.
  Accuracy on real camera defects has not been measured, and the reported figures are not evidence of it.
- **Technical defects only.** PIXELIQ does not recognise objects, semantic defects ("scratch on the product")
  or aesthetics. Deliberate stylistic choices (shallow depth of field, low-key lighting, film grain) can be
  reported as defects.
- **Independent heads can disagree.** Presence and severity, and the quality class, come from separate
  models. Disagreements are shown, not resolved.
- **Severity is uncalibrated** and weaker than presence for some defects (for example, overexposure severity
  reaches test F1 0.49 at the mild and 0.44 at the moderate level;
  [ml/reports/test_evaluation_2.md](ml/reports/test_evaluation_2.md)).
- **The reliability rule is not a detector with measured accuracy.** It flags images whose measurements fall
  outside the training ranges or whose properties (size, aspect ratio, grayscale, transparency) differ from
  the training data. It cannot show that a result is correct.
- **Training conditions.** Every training image was a PNG with a 1024 px long side. Compression was learned
  from JPEG qualities 3–45 (compressed) and ≥ 88 (labelled none); qualities 46–87 were never seen. Smaller
  images and aspect ratios above 2.1 are outside what was learned.
- **Operations.** No authentication, rate limiting or TLS; one process with a bounded queue; about 4.6
  analyses per second on the benchmark machine ([docs/benchmark.md](docs/benchmark.md)). Performance was
  measured on one machine only. Not ready for
  exposure to untrusted networks ([docs/architecture.md](docs/architecture.md) §7).
