# PIXELIQ — Implementation Roadmap

Status: Phase 0 and Phase 1 (dataset engineering) complete · Budget: 48 hours total

Every phase ends with explicit exit criteria. A phase is not complete until its checks pass and its docs are
updated. Time estimates include tests.

| Phase | Scope | Est. | Depends on |
|---|---|---|---|
| 0 | Foundation: inspection, architecture, plans, repo config | 1.5 h | — |
| 1 | Dataset engineering (sources, degradations, labels, splits, validation) — **done** | 5 h | 0 |
| 2 | Backend package + CV core (decoding, preprocessing, features) + feature tables | 5 h | 1 |
| 3 | Training, model selection, calibration, evaluation reports, model bundle | 6 h | 2 |
| 4 | Inference, decision, scoring, explanation, persistence, REST API | 6 h | 3 (bundle), 2 |
| 5 | Frontend | 8 h | 4 (contract) |
| 6 | Docker + Compose deployment | 3 h | 4, 5 |
| 7 | Real-world evaluation, samples, docs, final verification | 5 h | all |
| — | Buffer | 8.5 h | — |

Phases 4 and 5 can overlap once the response schema (Phase 4, step 1) is frozen: the frontend builds against
typed fixtures generated from real backend output.

---

## Phase 1 — Dataset engineering (implemented)

Scope changed from the original plan: dataset engineering was done first, as specified for Phase 1. The CV core moved to Phase 2.

1. Source acquisition (Wikimedia Commons "Quality images", per-image open licences) and a generic local-directory ingestion interface with provenance sidecar.
2. Validation, screening and de-duplication of sources; canonical 1024-px lossless copies.
3. Group-aware (per photographer) source split before any variant exists.
4. Deterministic degradation generator (blur, exposure, noise, compression, corruption; pairs; compound severe degradation) with effect verification.
5. Rule-based labels: per-defect ordinal severity, multi-label presence, overall ACCEPTABLE / DEGRADED / DEFECTIVE.
6. Manifests, automated validation (leakage, labels, parameters, files, balance) and a generated dataset card.

Details: `docs/dataset-engineering.md`. Code: `ml/data_engineering/`, `ml/scripts/`, `ml/tests/`.

**Exit:** tests, ruff and mypy green; real dataset generated; `validate_dataset` reports no failures; dataset card generated from real data.

## Phase 2 — Backend package, CV core and feature tables

1. `backend/pyproject.toml` with runtime deps and `[dev]` extras; editable install into the repository `.venv`.
2. `core/settings.py` (pydantic-settings, `PIXELIQ_` prefix), `core/logging.py`, `core/errors.py`.
3. `cv/decoding.py`: reuse the validated decoding rules from `ml/data_engineering/image_validator.py` (magic bytes, bomb limit, EXIF, alpha, 16-bit), plus a scoped truncated-decode `IntegrityReport` for uploads.
4. `cv/preprocessing.py`: canonical 1024-px analysis image (same resizing as dataset preparation).
5. `cv/features.py`: full candidate feature set, named and versioned. JPEG container metadata is excluded (it would leak labels on this dataset; see dataset-engineering §5.3).
6. `ml/scripts/extract_features.py`: run the serving extractor over `samples.jsonl` → feature table keyed by `sample_id`.
7. `main.py` with lifespan and `GET /api/v1/health` (reports `model_loaded: false` honestly).
8. Tests: directional feature tests on synthetic arrays; malformed-file tests.

**Exit:** `pytest` green; ruff and mypy clean; feature extraction < 300 ms at 1024 px; feature table for every valid sample.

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
