# PIXELIQ — Implementation Roadmap

Status: Phases 0–6 complete (Phase 5, the frontend, was built in Phase 4); Phase 7 complete except the real-world evaluation, which needs labelled real images. Requirement status: `docs/assessment-traceability.md` · Budget: 48 hours total

Every phase ends with explicit exit criteria. A phase is not complete until its checks pass and its docs are
updated. Time estimates include tests.

| Phase | Scope | Est. | Depends on |
|---|---|---|---|
| 0 | Foundation: inspection, architecture, plans, repo config | 1.5 h | — |
| 1 | Dataset engineering (sources, degradations, labels, splits, validation) — **done** | 5 h | 0 |
| 2 | CV feature extraction engine (decoding, preprocessing, features, schema) + feature tables — **done** | 5 h | 1 |
| 3 | Training, model selection, calibration, evaluation reports, model bundle — **done** | 6 h | 2 |
| 4 | Backend package, inference, persistence, REST API — **done**, together with the Phase 5 frontend | 6 h | 3 (bundle), 2 |
| 5 | Frontend — **done in Phase 4** | 8 h | 4 (contract) |
| 6 | Docker + Compose deployment — **not started** (Docker unavailable) | 3 h | 4, 5 |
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

## Phase 2 — CV feature extraction engine (implemented)

Scope changed from the original plan: Phase 2 was specified as the feature extraction engine only. The backend
package items planned here (`backend/pyproject.toml`, settings, logging, health endpoint) move to Phase 4,
which will import the engine instead of re-implementing it (decision log #13).

1. `ml/data_engineering/image_validator.decode_image`: the Phase 1 strict decoder extended with input metadata
   (stored size, EXIF orientation, alpha, frames); thread-safe; oversized images get their own error.
2. `ml/features/`: preprocessing (limits, alpha, grayscale, canonical analysis resolution), seven feature
   families (60 features), versioned schema with a pinned fingerprint, typed results with stable error codes.
3. `ml/scripts/extract_features.py` (feature table for every sample, manifest-hash verified) and
   `ml/scripts/feature_report.py` (train/validation-only validation report).
4. Tests: formats, colour modes, EXIF, limits, invalid/truncated/malformed inputs, edge-case finiteness,
   determinism, schema pinning, directional checks per family, CLIs.

Details and validation findings: `docs/feature-extraction.md`.

**Exit:** `pytest` green; ruff and mypy clean; feature table for every valid sample; validation report generated
from the train split. Timing is reported in `docs/feature-extraction.md` §9 against the 300 ms target. The
measurements depend on the environment and are not a serving guarantee.

## Phase 3 — Training and evaluation (implemented)

Implemented as specified for Phase 3, in `ml/training/`, with the CLIs `train_models`, `freeze_model` and
`evaluate_test`. It trains six binary defect-presence heads plus a 3-class quality classifier, using
photographer-grouped CV. The test split is locked until the bundle is frozen. Details, results and
deviations from the plan below are in `docs/model-training.md`. The Phase 3 extension added six severity heads
and a test-use ledger. Open items moved to Phase 4: the OOD check and evidence ranges, and per-prediction
explanations.

Original plan:

1. Threshold baseline B0; candidates M1–M4 with group-aware CV.
2. Feature selection report.
3. Model selection on validation; calibration; uncertainty threshold and OOD *k* chosen on validation.
4. Single test-split evaluation; reports + plots in `ml/reports/`.
5. Export release bundle with metadata and checksums.

**Exit:** `python -m ml.scripts.train && python -m ml.scripts.evaluate` reproduces reported metrics;
bundle loads via `pixeliq.ml.registry` with schema check.

## Phase 4 — Inference service and API (implemented)

Implemented on 2026-12-06 together with the frontend (Phase 5). As built: `docs/architecture.md`,
`docs/api-contract.md`, `docs/development.md`; measurements: `docs/benchmark.md`. Deviations from the plan
below, with reasons, are decisions #19–#29 in `docs/architecture.md` §10:

- no `decision`, `scoring` or `explanation` services and no weighted 0–100 score (a score derived from the
  quality classifier alone was added afterwards, decision #30): presence, severity and quality are
  separate model outputs; evidence and limitations come from the feature reference and the reports (#19, #23);
- no regional rule-based defects (#22); regional measurement maps with "unusual region" flags from clean
  training images were added afterwards (#32, `docs/regional-maps.md`); no preview storage (#26);
- `/health` and `/ready` at the root (#20);
- the OOD check is a feature-range count rule built in `ml/reference/` from train and validation only (#24);
- integration tests use the real frozen release, not a fixture bundle;
- serving constraints: bounded admission, request limits and the OpenCV thread count are implemented (#27);
  a running analysis has no time limit (it cannot be interrupted); several worker processes were **not**
  set up or measured: one uvicorn worker is documented, and each extra worker would load its own model copy.

Original plan:


0. Backend package (moved from Phase 2): `backend/pyproject.toml`, `core/settings.py`, `core/logging.py`,
   `core/errors.py`, `main.py` with `GET /api/v1/health`; the service calls `ml.features` for decoding and
   features (one implementation for training and serving).
1. Pydantic schemas (freeze contract; export OpenAPI + TS types).
2. `ml/registry.py`, `ml/inference.py`, OOD check.
3. `services/decision.py`, `scoring.py`, `explanation.py`, `analysis.py`.
4. `db/` models, session, repositories; preview storage.
5. Routers: analyze, analyses list/detail, preview, model.
6. Integration tests with a small fixture bundle: happy path, every error code, pagination, persistence round
   trip.
7. Serving constraints from `docs/feature-extraction.md` §9–10:
   - bounded extraction concurrency and per-request limits (size, time, memory);
   - worker processes, because Pillow decoding is serialised within a process;
   - the OpenCV thread count set once at application startup;
   - a repeatable latency and throughput benchmark, kept in the repository and run on the target hardware.

**Exit:** all endpoints pass integration tests; OpenAPI matches `api-contract.md`; p95 latency measured.

## Phase 5 — Frontend (implemented in Phase 4)

Built with React 19, Vite, TypeScript, Tailwind CSS 4, TanStack Query and React Router: Analyse, History,
Saved analysis and Model pages; Vitest + Testing Library tests on real API fixtures; a browser smoke test
(`frontend/scripts/browser-smoke.mjs`, headless Chrome or Edge over the DevTools protocol) instead of
Playwright. No charts, score gauge or staged progress: the result had no score at the time (#30 added one), and the upload shows a real
elapsed time instead of invented stages (#19, #29).

Original plan:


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

## Phase 6 — Deployment (implemented)

Docker Engine was installed in WSL2 after Phase 4 and decision #28 was superseded by #31. Backend and frontend
images, Compose with health checks, a named volume and a read-only model mount are in `docker/` and
`compose.yaml`. A clean-clone `build --no-cache` and the smoke test (upload, batch, errors, metrics, logs and
history across a restart) are recorded in `docs/benchmarks/docker-verification.md`.

Original plan:


1. Backend Dockerfile (multi-stage, non-root, healthcheck).
2. Frontend Dockerfile (build → Nginx with `/api` proxy, body-size limit, security headers).
3. `docker-compose.yml` with named volume and read-only model mount.
4. Verify from a clean clone: `docker compose up --build` → upload sample → history persists across restart.

**Exit:** clean-clone deployment works; documented in README.

## Phase 7 — Evaluation, samples, documentation (done except the real-world evaluation)

Done:
- the benchmark (`docs/benchmark.md`);
- licensed sample images with attribution and recorded predictions (`samples/`);
- calibration and reliability tables, and a distribution-shift stress test (`docs/calibration-and-reliability.md`);
- the failure gallery (`docs/explanations.md`);
- the model card, the reproducibility guide and `scripts/verify.sh`;
- the final traceability status.

Open: the real-world evaluation. The protocol, template and script are ready (`docs/real-world-evaluation.md`),
and 58 real photographs are collected, but no person has labelled them, and labels are not invented. An
exploratory check against AI-generated labels is reported separately (§7 there); it does not close this item.

Original plan:


1. Real-world labelled set; one-time evaluation; optional MOS correlation.
2. `sample_data/images/` with attribution; generated degraded examples via the generator.
3. Latency report.
4. README final: setup, architecture summary, results with real numbers, limitations, production gaps.
5. Traceability doc updated with evidence links; final full verification run.

**Exit:** every row in `assessment-traceability.md` has a passing verification reference.

---

## Stretch goals (only after Phase 7 exit)

Batch analysis endpoint (done: `POST /api/v1/analyze/batch` and the Batch page, decision #33); small CNN
comparison (not done); IsolationForest OOD (not done); Alembic migrations (not done); CI workflow (written: `.github/workflows/ci.yml`, decision #35; not yet run on GitHub, because the repository has no remote).
