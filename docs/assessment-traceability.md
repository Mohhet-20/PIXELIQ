# PIXELIQ — Assessment Traceability Matrix

Maps every mandatory requirement to its implementation module, verification method and assessment category.
"Evidence" is filled in as phases complete; a requirement is met only when its evidence column points to a
passing check or a generated report.

## Assessment weights

| Category | Weight | Primary deliverables |
|---|---|---|
| AI/ML implementation | 25 % | feature extractor, trained per-defect classifiers, calibration, per-prediction attribution, model interface |
| Computer vision understanding | 15 % | justified features, linear-light exposure model, canonical resolution, regional analysis, degradation physics |
| Model evaluation | 15 % | leakage-free splits, baseline vs. candidates, calibration metrics, per-operation breakdown, real-world test |
| Backend/API | 15 % | FastAPI service, validation, error envelope, persistence, history, OpenAPI |
| Frontend | 10 % | upload → result → history UI, charts, states, responsiveness |
| Deployment | 10 % | Dockerfiles, Compose, healthchecks, volumes, clean-clone run |
| Code quality/documentation | 10 % | structure, typing, tests, lint, docs, decision log |

## Requirement matrix

| # | Requirement | Implementation module(s) | Verification method | Category | Phase | Evidence |
|---|---|---|---|---|---|---|
| 1 | Accept an uploaded image | `api/routes/analyze.py`, `services/validation.py`; frontend `features/analysis/UploadZone` | Integration test (multipart upload → 201); Playwright upload | Backend/API, Frontend | 4, 5 | — |
| 2 | Detect blur / insufficient sharpness | `ml/features/sharpness.py`, ML head `blur` | Per-head test metrics (F1, κ, confusion matrix); directional unit tests; real-world blur subset | AI/ML, CV | 1, 2, 3 | Phase 1 (partial): labelled `blur` training data — `ml/data_engineering/degradations.py` (Gaussian/motion/defocus), `ml/tests/test_degradations.py`; Phase 2 (partial): 12 sharpness features, `test_features_directional.py` (Gaussian/motion/defocus/localized blur), dataset direction checks in `docs/feature-extraction.md` §8 |
| 3 | Detect underexposure | `ml/features/exposure.py`, ML head `underexposure` | Same as #2 for its head | AI/ML, CV | 1, 2, 3 | Phase 1 (partial): labelled `underexposure` data (linear-light EV shift); tests in `test_degradations.py`; Phase 2 (partial): exposure/histogram/regional features incl. linear-light key EV; directional tests; dataset checks in `feature-extraction.md` §8 |
| 4 | Detect overexposure | `ml/features/exposure.py`, ML head `overexposure` | Same as #2 for its head | AI/ML, CV | 1, 2, 3 | Phase 1 (partial): labelled `overexposure` data (linear-light EV shift + clipping); tests in `test_degradations.py`; Phase 2 (partial): highlight clipping (global + per tile), key EV; directional tests; dataset checks in `feature-extraction.md` §8 |
| 5 | Detect image noise | `ml/features/noise.py`, ML head `noise` | Same as #2; per-noise-type breakdown | AI/ML, CV | 1, 2, 3 | Phase 1 (partial): labelled `noise` data (Gaussian, salt-and-pepper); tests in `test_degradations.py`; Phase 2 (partial): texture-robust flat-area estimators + impulse fraction; texture-vs-noise test; texture-dependence analysis in `feature-extraction.md` §8 |
| 6 | Detect corruption / severe degradation | `ml/data_engineering/image_validator.py` + `ml/features/preprocessing.py` (error codes); `ml/features/corruption.py`; ML head `corruption` | Malformed-file unit tests; corruption head metrics; truncated-JPEG integration test | AI/ML, CV, Backend | 1, 2, 3, 4 | Phase 1 (partial): labelled `corruption` data (truncation, block shuffle, band loss, channel dropout; severity from measured damage) and compound severe degradation; strict decoder rejects truncated files (`test_image_validator.py`); Phase 2 (partial): invalid/truncated/malformed/oversized inputs return error codes with no features (`test_features_preprocessing.py`); 9 pixel-level damage features with directional tests |
| 7 | Identify potential visual defects (scoped) | `ml/features/compression.py` + ML head `compression`; `services/decision.py` regional rules (localized clipping, possible localized blur, color cast, low contrast) | Compression head metrics; rule unit tests on constructed images; scope documented in `ml-strategy.md` §2 | CV, AI/ML | 2, 3, 4 | Phase 1 (partial): labelled `compression` data (JPEG q bands); scope of potential defects fixed in `dataset-engineering.md` §6; Phase 2 (partial): phase-invariant blockiness on the native pixel grid; regional exposure/sharpness/colour features for the scoped rules |
| 8 | Genuine AI/ML decision component | `ml/` trained classifiers + `ml/registry.py` bundle; training scripts | Model selection report vs. threshold baseline B0; reproducible `train` + `evaluate` | AI/ML, Model evaluation | 3 | Phase 3: `ml/training/` (grouped CV, Dummy/LR/RF/HGB comparison, selection, thresholds, calibration, frozen bundle + test guard); `ml/reports/model_selection.md`, `ml/reports/test_evaluation.md`; `docs/model-training.md`; tests `test_training_*.py`. Dummy baseline replaces B0; `ml/registry.py` (serving loader) is Phase 4 — `ml.training.bundle.load_bundle` is the verified loader |
| 9 | Extract meaningful image characteristics | `ml/features/` (versioned schema `1.0.0`, 60 features) | Feature selection report; unit tests; statistics in API response | CV, AI/ML | 1, 2, 3 | Phase 2 (partial): `docs/feature-extraction.md` (definitions, units, validation findings); `test_features_schema.py` (pinned fingerprint, finiteness, determinism); `feature_report` CLI. Phase 3: no feature selection report, because no feature selection was done (all 60 features are used); feature- and family-level permutation importance in `ml/reports/model_selection.md` §8. |
| 10 | Overall quality score + classification | `services/scoring.py` (versioned aggregation) | Unit tests (bounds, monotonicity, label boundaries); score-vs-severity report; MOS correlation if available | AI/ML, Model evaluation | 4, 7 | — |
| 11 | Explain issues: severity, confidence (justified), statistics | `services/decision.py`, `services/explanation.py`; calibration in `ml/` | Calibration report (ECE, Brier, reliability plots); schema tests that rule/measurement outputs have `confidence: null` | AI/ML, Model evaluation | 3, 4 | Phase 3 (partial): calibration fitted on train OOF and chosen on validation; Brier, ECE and reliability tables for validation and test in `ml/reports/`. Phase 3 extension: six per-defect severity heads (0–3, uncalibrated arg-max), MAE / macro-MAE / QW κ / per-level P-R-F1 / confusion matrices on validation and test (`ml/reports/test_evaluation_2.md`, an extension on a previously used test split; `model-training.md` §6–7). |
| 12 | REST API | `api/` routers, `schemas/` | Integration tests per endpoint; OpenAPI consistency check against `api-contract.md` | Backend/API | 4 | — |
| 13 | Validate uploads, handle invalid images | `services/validation.py`, `ml/features/preprocessing.py`, `api/errors.py` | Tests for every error code (400/413/415/422); fuzz-style random-bytes test never returns 500 | Backend/API | 1, 2, 4 | Phase 1 (partial): shared decoding rules in `ml/data_engineering/image_validator.py`; `test_image_validator.py` (magic bytes, spoofed extension, random bytes, truncation, bomb limit, alpha, 16-bit, EXIF); Phase 2 (partial): extractor error codes for every invalid-input class, random-bytes test, array validation (`test_features_preprocessing.py`) |
| 14 | Persist analysis results | `db/models.py`, `db/repository.py` (SQLite, volume in Docker) | Round-trip integration test; restart persistence check in Docker | Backend/API, Deployment | 4, 6 | — |
| 15 | Analysis history endpoint | `GET /api/v1/analyses`, `/{id}` | Pagination/filter/sort tests; 404 test | Backend/API | 4 | — |
| 16 | Professional web interface | `frontend/` (analysis, history, model pages) | Vitest component tests; Playwright smoke; real screenshots in README | Frontend | 5 | — |
| 17 | Docker-based deployment | `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml` | Clean-clone `docker compose up --build` + health + upload check | Deployment | 6 | — |
| 18 | Reproducible evaluation, samples, documentation | `ml/scripts/*`, `ml/reports/`, `sample_data/`, `docs/`, README | One-command regeneration of reports; dataset card; README run-through from clean clone | Model evaluation, Code quality/docs | 2, 3, 7 | Phase 1 (partial): reproducible dataset pipeline + validation + generated `ml/reports/dataset_card.md`; `docs/dataset-engineering.md`; byte-reproducibility test `test_generation.py`; Phase 3: `train_models` → `freeze_model` → `evaluate_test` reproduce the reports; freeze verifies bit-identical validation predictions. |

## Cross-cutting constraint

| Constraint | Enforcement | Verification |
|---|---|---|
| No external AI/vision APIs | All inference in-process with local artifacts; no network clients in runtime deps | Dependency review in README; runtime test with network disabled in Docker (`network_mode` check / offline run) |
