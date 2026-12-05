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
| 2 | Detect blur / insufficient sharpness | `cv/features.py` (sharpness group), ML head `blur` | Per-head test metrics (F1, κ, confusion matrix); directional unit tests; real-world blur subset | AI/ML, CV | 1, 3 | Phase 1 (partial): labelled `blur` training data — `ml/data_engineering/degradations.py` (Gaussian/motion/defocus), `ml/tests/test_degradations.py` |
| 3 | Detect underexposure | `cv/features.py` (exposure/histogram), ML head `underexposure` | Same as #2 for its head | AI/ML, CV | 1, 3 | Phase 1 (partial): labelled `underexposure` data (linear-light EV shift); tests in `test_degradations.py` |
| 4 | Detect overexposure | `cv/features.py` (exposure/histogram), ML head `overexposure` | Same as #2 for its head | AI/ML, CV | 1, 3 | Phase 1 (partial): labelled `overexposure` data (linear-light EV shift + clipping); tests in `test_degradations.py` |
| 5 | Detect image noise | `cv/features.py` (noise group), ML head `noise` | Same as #2; per-noise-type breakdown | AI/ML, CV | 1, 3 | Phase 1 (partial): labelled `noise` data (Gaussian, salt-and-pepper); tests in `test_degradations.py` |
| 6 | Detect corruption / severe degradation | `cv/decoding.py` integrity report; `cv/features.py` corruption group; ML head `corruption` | Malformed-file unit tests; corruption head metrics; truncated-JPEG integration test | AI/ML, CV, Backend | 1, 3, 4 | Phase 1 (partial): labelled `corruption` data (truncation, block shuffle, band loss, channel dropout; severity from measured damage) and compound severe degradation; strict decoder rejects truncated files (`test_image_validator.py`) |
| 7 | Identify potential visual defects (scoped) | ML head `compression`; `services/decision.py` regional rules (localized clipping, possible localized blur, color cast, low contrast) | Compression head metrics; rule unit tests on constructed images; scope documented in `ml-strategy.md` §2 | CV, AI/ML | 3, 4 | Phase 1 (partial): labelled `compression` data (JPEG q bands); scope of potential defects fixed in `dataset-engineering.md` §6 |
| 8 | Genuine AI/ML decision component | `ml/` trained classifiers + `ml/registry.py` bundle; training scripts | Model selection report vs. threshold baseline B0; reproducible `train` + `evaluate` | AI/ML, Model evaluation | 3 | — |
| 9 | Extract meaningful image characteristics | `cv/features.py` (versioned schema) | Feature selection report; unit tests; statistics in API response | CV, AI/ML | 1, 3 | — |
| 10 | Overall quality score + classification | `services/scoring.py` (versioned aggregation) | Unit tests (bounds, monotonicity, label boundaries); score-vs-severity report; MOS correlation if available | AI/ML, Model evaluation | 4, 7 | — |
| 11 | Explain issues: severity, confidence (justified), statistics | `services/decision.py`, `services/explanation.py`; calibration in `ml/` | Calibration report (ECE, Brier, reliability plots); schema tests that rule/measurement outputs have `confidence: null` | AI/ML, Model evaluation | 3, 4 | — |
| 12 | REST API | `api/` routers, `schemas/` | Integration tests per endpoint; OpenAPI consistency check against `api-contract.md` | Backend/API | 4 | — |
| 13 | Validate uploads, handle invalid images | `services/validation.py`, `cv/decoding.py`, `api/errors.py` | Tests for every error code (400/413/415/422); fuzz-style random-bytes test never returns 500 | Backend/API | 1, 4 | Phase 1 (partial): shared decoding rules in `ml/data_engineering/image_validator.py`; `test_image_validator.py` (magic bytes, spoofed extension, random bytes, truncation, bomb limit, alpha, 16-bit, EXIF) |
| 14 | Persist analysis results | `db/models.py`, `db/repository.py` (SQLite, volume in Docker) | Round-trip integration test; restart persistence check in Docker | Backend/API, Deployment | 4, 6 | — |
| 15 | Analysis history endpoint | `GET /api/v1/analyses`, `/{id}` | Pagination/filter/sort tests; 404 test | Backend/API | 4 | — |
| 16 | Professional web interface | `frontend/` (analysis, history, model pages) | Vitest component tests; Playwright smoke; real screenshots in README | Frontend | 5 | — |
| 17 | Docker-based deployment | `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml` | Clean-clone `docker compose up --build` + health + upload check | Deployment | 6 | — |
| 18 | Reproducible evaluation, samples, documentation | `ml/scripts/*`, `ml/reports/`, `sample_data/`, `docs/`, README | One-command regeneration of reports; dataset card; README run-through from clean clone | Model evaluation, Code quality/docs | 2, 3, 7 | Phase 1 (partial): reproducible dataset pipeline + validation + generated `ml/reports/dataset_card.md`; `docs/dataset-engineering.md`; byte-reproducibility test `test_generation.py` |

## Cross-cutting constraint

| Constraint | Enforcement | Verification |
|---|---|---|
| No external AI/vision APIs | All inference in-process with local artifacts; no network clients in runtime deps | Dependency review in README; runtime test with network disabled in Docker (`network_mode` check / offline run) |
