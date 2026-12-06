# PIXELIQ — Reviewer guide

Developed and maintained by **Balaka Mohhet**. This page is the shortest complete path through the project:
what it does, how it works, how it was built and evaluated, where it fails, and where each piece of evidence
is. Every figure here is taken from a generated report in the repository and links to it.

## 1. What PIXELIQ does

A web application that analyses an uploaded image for six technical defects (blur, underexposure,
overexposure, noise, compression artifacts, corruption) and gives an overall quality class (ACCEPTABLE,
DEGRADED, DEFECTIVE) with a 0–100 score. For each defect it reports a calibrated presence probability against
a frozen threshold and a separately predicted severity (none, mild, moderate, severe; labelled uncalibrated).
It shows the measurements behind each result, per-tile regional maps, and a reliability status that says how
closely the image resembles the training data. Results are stored in SQLite and can be browsed. Everything runs
locally; no external AI or vision service is called.

It does **not** recognise objects, semantic damage (scratches, dust, obstructions) or aesthetics.

## 2. Architecture and inference pipeline

```
browser (React SPA) ─► nginx (static files, body limits, optional rate limit) ─► FastAPI
FastAPI: size/format checks ─► strict decode ─► canonical RGB, long side ≤ 1024 px ─► 60 measurements
       ─► 6 presence heads + calibrators + frozen thresholds ─► 6 severity heads ─► quality classifier
       ─► agreement check, evidence and sensitivity, regional maps, reliability rule ─► SQLite ─► JSON
```

| Layer | Where | Notes |
|---|---|---|
| Measurements | `ml/features/` | sharpness, exposure, contrast, noise, JPEG blockiness, corruption and colour statistics, global and per tile; schema fingerprint `4954989d…` |
| Model | `ml/artifacts/release/` | scikit-learn HistGradientBoosting bundle, SHA-256 `275dd294…`, checked at start-up and mounted read-only in Docker |
| Service | `backend/src/pixeliq/` | routes, validation, bounded analysis queue, error envelope, history, JSON logs, `/metrics` |
| Frontend | `frontend/src/` | upload, batch, result, history and model pages |
| Deployment | `compose.yaml`, `frontend/nginx/` | two containers, health checks, non-root, read-only backend filesystem |

Design decisions and their reasons are in [architecture.md](architecture.md) (decision log);
the response format in [api-contract.md](api-contract.md).

## 3. Dataset and synthetic degradation

- **Sources:** 603 curated Wikimedia Commons "Quality images" (CC licences and public domain), from 429
  independent photographer groups ([dataset card](../ml/reports/dataset_card.md)).
- **Splits by photographer**, so no photographer appears in two splits: train 422 sources (305 groups),
  validation 90 (61), test 91 (63).
- **Degradations** are generated from each clean source with known parameters, so every label (presence,
  severity, quality) is known by construction: 6 615 PNG images at a 1024 px long side
  ([dataset-engineering.md](dataset-engineering.md)). A degradation is kept only if its measured effect
  matches the intended severity.
- **Consequence:** the model learned *synthetic* defects on well-exposed, curated photographs. That is the main
  limitation (§5).

## 4. Model selection and evaluation

- **Selection** ([model-training.md](model-training.md), [model_selection.md](../ml/reports/model_selection.md)):
  grouped 5-fold cross-validation on train for hyperparameters and thresholds; family and calibration chosen
  on validation. Validation presence macro F1: dummy 0.324, logistic regression 0.899, random forest 0.924,
  HistGradientBoosting 0.942 (selected).
- **Later family check** (not used to change the model;
  [model_family_experiment.md](../ml/reports/model_family_experiment.md)): ExtraTrees reaches 0.918 presence and
  0.874 quality macro F1 with a 20 times larger model; an unsupervised Isolation Forest reaches any-defect
  ROC-AUC 0.898 against 0.993 for the supervised heads. Neither justifies a change.
- **Against hand rules** ([rule_baseline.md](../ml/reports/rule_baseline.md)): presence macro F1 0.767 → 0.942.
- **Locked synthetic test split** (998 images from 91 unseen sources;
  [test_evaluation_2.md](../ml/reports/test_evaluation_2.md)): presence F1 0.888 (corruption) to 0.988
  (compression), quality accuracy 0.907 and macro F1 0.914, top-label ECE 0.019. Every use of the split is
  logged in `ml/reports/test_evaluations.jsonl`; it has been used twice, and the report says so.
- **Calibration** ([calibration-and-reliability.md](calibration-and-reliability.md)): presence and quality
  probabilities are calibrated on train out-of-fold predictions; severity is not and is labelled so.

## 5. Known limitations and failure cases

| Limitation | Evidence |
|---|---|
| No human-labelled real-world accuracy. 58 phone photographs are collected but unlabelled; an AI-label comparison is exploratory only | [real-world-evaluation.md](real-world-evaluation.md) §7–8 |
| JPEG quality 46–87 (typical of messaging apps) was never in training; such uploads are marked `limited` and often flagged as compression | [jpeg_reliability.md](../ml/reports/jpeg_reliability.md), [stress_test.md](../ml/reports/stress_test.md) |
| Horizontal or vertical motion blur of 5–9 px is detected in only 44–69 % of validation images (diagonal: 89–99 %); boosting colour saturation raises corruption detections from 8 % to 28–81 %, with no reliability warning. Controlled changes to validation images, not real-world accuracy | [readiness_audit.md](../ml/reports/readiness_audit.md) |
| Screenshots and scanned documents are outside the intended use and get confident results with no meaning | [model-card.md](model-card.md) (intended use) |
| Regional "unusual" flags rarely fire on local defects (0–42 % of synthetic patches), though they almost never misplace one; flags relative to the rest of the image were tested and not adopted (better for blur and noise, worse for overexposure) | [localization.md](../ml/reports/localization.md), [localization_relative.md](../ml/reports/localization_relative.md) |
| Stylistic choices (bokeh, low-key, film grain, paintings) can read as defects | [failure_gallery.md](../ml/reports/failure_gallery.md), [failure-examples.md](failure-examples.md) |
| No authentication or TLS; rate limiting is optional and off by default | [deployment.md](deployment.md), [architecture.md](architecture.md) §7 |
| CI workflow written and run locally, never on GitHub (no remote) | [reproducibility.md](reproducibility.md) |

## 6. Run, test and reproduce

```bash
docker compose up --build -d          # http://127.0.0.1:8080
bash scripts/docker-smoke.sh          # end-to-end check of the running stack
bash scripts/verify.sh                # ruff, mypy, pytest with coverage, frozen-artifact integrity,
                                      # prettier, eslint, tsc, vitest, frontend build
```

Local development without Docker: [development.md](development.md). Rebuilding the dataset and model from the
source list (hours of computation) and regenerating every report: [reproducibility.md](reproducibility.md).
`verify.sh` fails if the model file, the feature engine, the frozen release or the test reports differ from
their committed versions.

## 7. Where to find the evidence

| Question | Look at |
|---|---|
| Does each brief requirement exist, and how was it verified? | [assessment-traceability.md](assessment-traceability.md) |
| How accurate is it on unseen (synthetic) images? | [test_evaluation_2.md](../ml/reports/test_evaluation_2.md), [model-card.md](model-card.md) |
| Why this model? | [model_selection.md](../ml/reports/model_selection.md), [model_family_experiment.md](../ml/reports/model_family_experiment.md) |
| Where does it fail? | [failure_gallery.md](../ml/reports/failure_gallery.md), [stress_test.md](../ml/reports/stress_test.md), [readiness_audit.md](../ml/reports/readiness_audit.md), [real-world-evaluation.md](real-world-evaluation.md) §8–9 |
| Does localisation work? | [localization.md](../ml/reports/localization.md), [localization_relative.md](../ml/reports/localization_relative.md), [regional-maps.md](regional-maps.md) |
| Does the deployment work? | [benchmarks/docker-verification.md](benchmarks/docker-verification.md), [benchmark.md](benchmark.md) |
| What would a real-world evaluation need? | [real-world-evaluation.md](real-world-evaluation.md) §3–5 and the annotation tool `backend/scripts/annotate.py` |

PIXELIQ was developed with AI-assisted coding tools; the design decisions, verification and evidence are
documented in the files above.
