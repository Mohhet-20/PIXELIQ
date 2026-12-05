# PIXELIQ — Implementation Roadmap

Status: Phase 0 complete · Budget: 48 hours total

Every phase ends with explicit exit criteria. A phase is not complete until its checks pass and its docs are
updated. Time estimates include tests.

| Phase | Scope | Est. | Depends on |
|---|---|---|---|
| 0 | Foundation: inspection, architecture, plans, repo config | 1.5 h | — |
| 1 | Backend package + CV core (decoding, preprocessing, features) | 5 h | 0 |
| 2 | Dataset pipeline (sources, degradation generator, splits, features) | 5 h | 1 |
| 3 | Training, model selection, calibration, evaluation reports, model bundle | 6 h | 2 |
| 4 | Inference, decision, scoring, explanation, persistence, REST API | 6 h | 3 (bundle), 1 |
| 5 | Frontend | 8 h | 4 (contract) |
| 6 | Docker + Compose deployment | 3 h | 4, 5 |
| 7 | Real-world evaluation, samples, docs, final verification | 5 h | all |
| — | Buffer | 8.5 h | — |

Phases 4 and 5 can overlap once the response schema (Phase 4, step 1) is frozen: the frontend builds against
typed fixtures generated from real backend output.

---

## Phase 1 — Backend package and CV core

1. `backend/pyproject.toml` with runtime deps, `[ml]` and `[dev]` extras; `.venv` on Python 3.11; editable install.
2. `core/settings.py` (pydantic-settings, `PIXELIQ_` prefix), `core/logging.py`, `core/errors.py`.
3. `cv/decoding.py`: magic-byte sniff, bomb limits, EXIF transpose, RGB conversion, alpha flattening, 16-bit
   handling, scoped truncated-decode with `IntegrityReport`.
4. `cv/preprocessing.py`: canonical 1024-px analysis image.
5. `cv/features.py`: full candidate feature set, named + versioned.
6. `main.py` with lifespan and `GET /api/v1/health` (reports `model_loaded: false` honestly).
7. Tests: synthetic arrays verifying each feature responds in the expected direction (more blur → lower
   sharpness; brighter → higher mean, etc.); malformed-file tests (random bytes, truncated JPEG, PNG with
   wrong extension, zero-byte, oversized dimensions header).

**Exit:** `pytest` green; `ruff check` + `mypy` on `cv/` and `core/` clean; feature extraction < 300 ms at 1024 px.

## Phase 2 — Dataset pipeline

1. Licence review; `ml/scripts/acquire_sources.py` (download + checksum, no redistribution).
2. Source screening + group split by source id.
3. `ml/configs/degradations.toml`; `ml/scripts/generate_dataset.py` (deterministic per-sample RNG).
4. Visual severity grid for band verification; adjust bands.
5. `ml/scripts/extract_features.py` using `pixeliq.cv`.
6. Dataset card generated.

**Exit:** manifest + features regenerate identically from a clean run (hash compare); leakage test passes;
label distribution reported.

## Phase 3 — Training and evaluation

1. Threshold baseline B0; candidates M1–M4 with group-aware CV.
2. Feature selection report.
3. Model selection on validation; calibration; uncertainty threshold and OOD *k* chosen on validation.
4. Single test-split evaluation; reports + plots in `ml/reports/`.
5. Export release bundle with metadata and checksums.

**Exit:** `python -m ml.scripts.train && python -m ml.scripts.evaluate` reproduces reported metrics;
bundle loads via `pixeliq.ml.registry` with schema check.

## Phase 4 — Inference service and API

1. Pydantic schemas (freeze contract; export OpenAPI + TS types).
2. `ml/registry.py`, `ml/inference.py`, OOD check.
3. `services/decision.py`, `scoring.py`, `explanation.py`, `analysis.py`.
4. `db/` models, session, repositories; preview storage.
5. Routers: analyze, analyses list/detail, preview, model.
6. Integration tests with a small fixture bundle: happy path, every error code, pagination, persistence round
   trip.

**Exit:** all endpoints pass integration tests; OpenAPI matches `api-contract.md`; p95 latency measured.

## Phase 5 — Frontend

1. Vite + React + TS + Tailwind scaffold; design tokens (type scale, neutral palette, one accent, severity colours).
2. Typed API client + TanStack Query.
3. Analyze page: drop-zone with client-side pre-checks, preview, staged progress, result layout
   (score gauge, label, defect table with severity/confidence/uncertainty, evidence, statistics charts:
   luminance histogram, regional heatmaps, feature bars vs. reference ranges), explanation panel.
4. History page: paginated table with filters, detail view.
5. Model page: model card from `/api/v1/model`.
6. Loading, empty, error states; responsive; keyboard and screen-reader basics.
7. Tests: Vitest + Testing Library for components; Playwright smoke test against the running stack.

**Exit:** `npm run build`, `npm run lint`, `tsc --noEmit`, Vitest and Playwright smoke green.

## Phase 6 — Deployment

1. Backend Dockerfile (multi-stage, non-root, healthcheck).
2. Frontend Dockerfile (build → Nginx with `/api` proxy, body-size limit, security headers).
3. `docker-compose.yml` with named volume and read-only model mount.
4. Verify from a clean clone: `docker compose up --build` → upload sample → history persists across restart.

**Exit:** clean-clone deployment works; documented in README.

## Phase 7 — Evaluation, samples, documentation

1. Real-world labelled set; one-time evaluation; optional MOS correlation.
2. `sample_data/images/` with attribution; generated degraded examples via the generator.
3. Latency report.
4. README final: setup, architecture summary, results with real numbers, limitations, production gaps.
5. Traceability doc updated with evidence links; final full verification run.

**Exit:** every row in `assessment-traceability.md` has a passing verification reference.

---

## Stretch goals (only after Phase 7 exit)

Batch analysis endpoint; small CNN comparison; IsolationForest OOD; Alembic migrations; CI workflow.
