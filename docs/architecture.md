# PIXELIQ — System Architecture

Status: Phase 0 baseline · Last updated: 2026-12-05

This document is the architectural source of truth. Later phases implement it; deviations must be recorded in the
"Decision log" at the bottom with a reason.

---

## 1. Purpose and scope

PIXELIQ accepts an uploaded image and returns an explained quality assessment:

- Six **ML-predicted defect assessments** (blur, underexposure, overexposure, noise, compression artifacts,
  corruption/severe degradation), each with an ordinal severity and a calibrated confidence.
- **Integrity checks** on the file itself (decodability, truncation) — deterministic, no confidence value.
- **Potential visual defects** from regional measurements (localized clipping, localized blur, color cast,
  low contrast) — rule-based, explicitly labelled as such, no confidence value.
- **Image statistics** that justify every finding.
- An **overall quality score (0–100)** and **quality label**, computed by a documented, versioned aggregation of
  the ML outputs.

Out of scope: semantic defect recognition (e.g., "scratch on a product", "face out of focus"), aesthetic judgement,
and any external AI/vision API. See `ml-strategy.md` §2 for the precise defect scope.

---

## 2. Processing pipeline

```
 Upload (multipart)
   │
   ▼
 [api]        Request handling — size-capped streaming read, request id, error mapping
   │
   ▼
 [services/validation]  Magic-byte sniffing, size / dimension / pixel-count limits
   │
   ▼
 [ml.features: decode]  Strict decode (Pillow, bomb limits) → EXIF orientation → RGB uint8 + input metadata;
   │                    undecodable / truncated / oversized inputs stop here with an error code
   ▼
 [ml.features: preprocessing]  Canonical analysis image: long side ≤ 1024 px (INTER_AREA, never upscaled)
   │
   ▼
 [ml.features: families]       Versioned 60-feature vector (global + regional tile statistics)
   │
   ▼
 [ml/inference]         QualityModel.predict(features) → per-defect severity probabilities
   │                    + per-prediction feature contributions + out-of-distribution check
   ▼
 [services/decision]    Severity selection, confidence policy, uncertainty flags,
   │                    rule-based potential defects, quality score + label
   ▼
 [services/explanation] Human-readable explanation from contributions + statistics
   │
   ▼
 [db/repository]        Persist analysis, issues, statistics, model version, timing
   │
   ▼
 [api/schemas]          Pydantic response model → JSON
   │
   ▼
 Frontend               Upload → progress → score, issues, statistics charts, explanation, history
```

Each stage is a plain Python function or class with typed inputs and outputs. No stage imports FastAPI except
`api/`. No stage except `db/` imports SQLAlchemy. `ml.features` and the model code have no knowledge of HTTP or
the database.

---

## 3. Repository structure

```
PIXELIQ/
├── backend/
│   ├── pyproject.toml            # package metadata; deps; extras: [ml], [dev]
│   ├── requirements.lock         # fully pinned runtime lock (generated)
│   ├── src/pixeliq/
│   │   ├── api/                  # FastAPI routers, dependencies, error handlers (HTTP only)
│   │   ├── core/                 # settings (pydantic-settings), logging, errors, constants
│   │   ├── db/                   # SQLAlchemy engine/session, ORM models, repositories
│   │   ├── schemas/              # Pydantic request/response models (API contract)
│   │   ├── services/             # validation, analysis orchestration, decision, scoring, explanation
│   │   ├── ml/                   # model interface, artifact loading, inference, OOD check
│   │   └── main.py               # app factory + lifespan (model loaded once)
│   └── tests/
│       ├── unit/                 # decision logic, scoring, validation (features: ml/tests)
│       ├── integration/          # API + DB with a test model artifact
│       └── fixtures/             # tiny generated images (created by test code, not binaries where possible)
├── frontend/
│   └── src/
│       ├── app/                  # router, providers, layout shell
│       ├── features/analysis/    # upload, progress, result views
│       ├── features/history/     # history list and detail
│       ├── components/ui/        # shared primitives (Button, Card, Badge, Meter…)
│       ├── services/             # typed API client
│       ├── types/                # API types mirroring backend schemas
│       └── styles/               # Tailwind entry, design tokens
├── ml/                           # run from the repo root: python -m ml.scripts.<name>
│   ├── requirements.txt          # pinned dataset/ML dependencies (root .venv)
│   ├── configs/                  # dataset.toml; training.toml (Phase 3)
│   ├── data_engineering/         # Phase 1: acquisition, source loading, degradations, labelling,
│   │                             #   splitting, generation, validation, statistics, strict decoder
│   ├── features/                 # Phase 2: preprocessing, feature families, schema, extractor, table I/O
│   ├── training/                 # Phase 3: targets, data checks, grouped CV, models, severity heads, selection,
│   │                             #   calibration, metrics, explainability, bundle + test guard and ledger,
│   │                             #   training-design audit, reports
│   ├── scripts/                  # acquire_commons, prepare_dataset, generate_degradations,
│   │                             #   validate_dataset, dataset_report, extract_features, feature_report,
│   │                             #   train_models, freeze_model, evaluate_test, audit_training
│   ├── tests/                    # pytest, synthetic fixtures only
│   ├── datasets/                 # (git-ignored) source/, prepared/, generated/<split>/, manifests/, features/
│   ├── artifacts/
│   │   ├── runs/                 # (git-ignored) every training run
│   │   └── release/              # the single selected model bundle (committed if small)
│   └── reports/                  # committed evaluation reports generated by scripts
├── sample_data/images/           # small, licence-clear demo images + ATTRIBUTION.md
├── docs/
├── scripts/                      # dev convenience scripts (setup, run, verify)
├── docker-compose.yml
├── .env.example
└── README.md
```

### Structural decisions

| Decision | Reason |
|---|---|
| Feature extraction lives in `ml/features` and the backend imports it | Training scripts and the API call the **same** extractor. One implementation → no train/serve skew (decision #13). |
| `models/` from the starter layout is split into `db/` (ORM) and `ml/` (predictive model) | "models" is ambiguous in a project that has both. |
| `ml/` at repo root holds dataset generation, feature extraction, training and evaluation | Only `ml/features` (and the decoder it uses) is needed at runtime; the other offline workflows stay out of the API image. |
| No `notebooks/` directory | Every reported number must come from a script that can be re-run. Notebooks may be added later for exploration only. |
| `frontend/src/features/*` instead of separate `pages/`, `hooks/` trees | Co-locates each feature's components, hooks and queries; fewer cross-tree imports. |
| Configs are TOML | `tomllib` is in the standard library on 3.11; no YAML dependency. |

---

## 4. Module responsibilities and interfaces

### 4.1 `ml.features` — measurements (deterministic)

- `extract_features_from_bytes(data) / _from_file(path) / _from_array(array) -> ExtractionResult` —
  either a complete, finite, ordered 60-feature vector plus separate input metadata (format, stored and
  oriented size, EXIF orientation, alpha, analysis scale, schema version and fingerprint), or a stable error
  code and no features. Nothing is imputed.
- Decoding reuses `ml/data_engineering/image_validator.decode_image` (magic bytes, bomb limit, strict
  truncation handling, EXIF, alpha over white, 16-bit), the same rules the dataset was built with.
- Scale-dependent features use a canonical analysis image whose long side is at most 1024 px (`INTER_AREA`,
  never upscaled; the scale is recorded). JPEG blocking is measured on the native-resolution pixel grid.
- Full definitions, units and limitations: `docs/feature-extraction.md`.

### 4.2 `ml/` — predictions

```python
class QualityModel(Protocol):
    metadata: ModelMetadata            # version, algorithm, feature schema version + hash, label schema, metrics
    def predict(self, x: FeatureVector) -> ModelPrediction: ...
    def contributions(self, x: FeatureVector) -> dict[str, dict[str, float]] | None: ...

@dataclass
class ModelPrediction:
    per_defect: dict[DefectType, SeverityDistribution]   # P(none), P(mild), P(moderate), P(severe)
    ood: OODReport                                       # in-distribution check against training feature ranges
```

- `ml/registry.py` loads a **model bundle** (`model.*`, `metadata.json`, `feature_ranges.json`, checksums).
  Loading refuses a bundle whose feature schema version/hash differs from the running extractor.
- Implementations: `SklearnBundleModel` (Random Forest, logistic regression, HistGradientBoosting) and
  `XGBoostBundleModel`. Swapping the deployed model = replacing `ml/artifacts/release/`, no code change.

### 4.3 `services/` — interpretation and orchestration

- `validation` — upload limits and content sniffing (see §7).
- `decision` — turns probabilities into severity + confidence under the confidence policy
  (`ml-strategy.md` §8); computes rule-based potential defects from regional statistics.
- `scoring` — versioned quality score and label (`SCORING_VERSION`).
- `explanation` — composes the summary from the top feature contributions and the evidence statistics.
- `analysis` — orchestrates the pipeline; the only service the API calls.

### 4.4 `db/` — persistence

- SQLAlchemy 2.x typed ORM, synchronous engine, SQLite with WAL mode; `DATABASE_URL` makes Postgres a
  configuration change.
- Tables (initial): `analyses` (one row per analysis, summary columns for filtering + full result JSON),
  `analysis_issues` (one row per reported issue, queryable by type/severity).
- Schema created at startup with `create_all`; Alembic deferred unless the schema changes after first
  deployment (documented trade-off).

### 4.5 `api/` — HTTP

- Thin routers: parse → call `services.analysis` → map to schema. No CV/ML logic.
- CPU-bound analysis runs in the thread pool (sync dependency / `run_in_threadpool`) so the event loop stays
  responsive.
- Model and DB engine are created once in the FastAPI `lifespan` and injected via dependencies; tests inject a
  small fixture model.

---

## 5. Distinguishing kinds of output

Every finding carries a `source` field. The frontend renders sources differently.

| `source` | Produced by | Confidence | Example |
|---|---|---|---|
| `measurement` | `ml.features` | never | `sharp_laplacian_var = 41.2` |
| `ml_model` | `ml/` | calibrated probability | blur: moderate, confidence 0.87 |
| `rule` | `services/decision` | never (`null`) | localized highlight clipping in 3 of 16 tiles |
| `integrity` | `ml.features` decoder | never (deterministic) | `decode_failed`: file truncated (no features produced) |
| `aggregate` | `services/scoring` | never | quality score 64 → "Fair" |

If the model is uncertain (low max probability, or input out of the training distribution) the response says so
in `reliability`, and the UI shows the finding as "uncertain" rather than hiding it or inflating it.

---

## 6. Configuration

All runtime configuration is environment-based via `pydantic-settings` with prefix `PIXELIQ_` (see
`.env.example`). No secrets are needed for the core application; none are committed. Settings are validated
at startup and the app refuses to start on invalid values.

---

## 7. Security and reliability design

| Threat / failure | Control |
|---|---|
| Oversized upload / memory exhaustion | Streaming read with hard byte cap (`PIXELIQ_MAX_UPLOAD_BYTES`, default 15 MiB) → 413. Nginx `client_max_body_size` mirrors it in Docker. |
| Decompression bomb | `PIL.Image.MAX_IMAGE_PIXELS` set from config (default 50 MP); `DecompressionBombWarning` escalated to error → 422. Dimensions checked from header **before** full decode. |
| Spoofed extension / content type | Format determined from magic bytes and Pillow's identified format; extension and `Content-Type` are ignored for decisions (logged only). Allow-list: JPEG, PNG, WebP, BMP. |
| Malformed / hostile file | Decode inside try/except mapping every decoder error to 422 `IMAGE_DECODE_FAILED`; truncated files decoded under a scoped tolerant mode only to produce an integrity finding. Animated images: first frame only. |
| Path traversal / overwrite | Client filename is never used as a path; stored only as sanitized display text (length-capped). Server-side names are UUID4. |
| Stored payload execution | Original bytes are not stored. Optional preview is **re-encoded** (WebP, max 512 px, metadata stripped) into a dedicated directory outside any served code path; served with explicit `Content-Type` and `X-Content-Type-Options: nosniff`. |
| SQL injection | ORM / bound parameters only; no string-built SQL. |
| Untrusted model artifacts | `joblib`/pickle is code execution: bundles are only loaded from the configured local directory and verified against SHA-256 checksums in `metadata.json`. XGBoost models use the native JSON format. |
| Cross-origin abuse | CORS allow-list from `PIXELIQ_CORS_ORIGINS`; same-origin via Nginx proxy in Docker. |
| Information leakage | Error responses use stable codes and safe messages; stack traces only in logs; request id returned for correlation. |
| Container hardening | Non-root user, slim base image, no build tools in runtime stage, read-only model directory. |

Rate limiting and authentication are out of scope for the assessment and are listed as production gaps in
the README.

---

## 8. Deployment topology

```
 browser ──► frontend container (Nginx: static SPA + reverse proxy /api) ──► backend container (Uvicorn/FastAPI)
                                                                              │
                                                                              ├── volume: pixeliq-data (SQLite DB, previews)
                                                                              └── read-only: ml/artifacts/release (model bundle)
```

- `docker compose up --build` is the single deployment command.
- Backend healthcheck: `GET /api/v1/health`. Frontend depends on backend being healthy.
- Images: `python:3.11-slim` (backend), `node:24-alpine` build stage → `nginx:alpine` runtime (frontend).

---

## 9. Performance budget

| Stage | Target (CPU, 12 MP JPEG) |
|---|---|
| Decode + resize | < 250 ms |
| Feature extraction at 1024 px | < 300 ms |
| Inference + decision | < 50 ms |
| End-to-end p95 | < 1.5 s |

Measured and reported in Phase 7 (`ml/reports/latency.md`), not assumed.

---

## 10. Decision log

| # | Date | Decision | Alternatives considered | Reason |
|---|---|---|---|---|
| 1 | 2026-12-05 | Python 3.11 for backend and Docker | 3.12 (newest numpy/xgboost/shap), 3.14 | 3.11.9 is the local default; all required libraries have 3.11-compatible releases; avoids a second local interpreter. |
| 2 | 2026-12-05 | OpenCV 4.14 (`opencv-python-headless`) | 5.1 | 5.x is a new major line; 4.14 is mature and covers every operation needed. |
| 3 | 2026-12-05 | Hybrid: engineered features + supervised tree ensembles | CNN on pixels | Small synthetic dataset, CPU-only, 48 h budget, explainability requirement. A CNN is a stretch goal. |
| 4 | 2026-12-05 | Ordinal severity per defect (4 classes) rather than binary presence only | binary multi-label; regression | Severity is required in the output and the generation parameters give exact severity labels. |
| 5 | 2026-12-05 | Score is an engineered aggregation of ML outputs, not a learned regressor | train regressor on MOS | No ground-truth quality score exists for synthetic data; aggregation is transparent and validated against MOS if a licensed MOS dataset is used. |
| 6 | 2026-12-05 | TypeScript 6.0.x, not 7.0 | 7.0.2 | `typescript-eslint` 8.74 supports TypeScript < 6.1. |
| 7 | 2026-12-05 | SQLite + `create_all`, Alembic deferred | Alembic from day one | Single-node assessment deployment; schema frozen before first deploy. |
| 8 | 2026-12-05 | Dataset engineering implemented first (Phase 1), CV core moved to Phase 2 | original order | Phase 1 specification. The image-decoding rules written for the dataset (`ml/data_engineering/image_validator.py`) are reused by the backend in Phase 2, so the rules stay the same. |
| 9 | 2026-12-05 | One repository-root `.venv` | `backend/.venv` | Offline ML workflows and the backend share CV dependencies and must use identical library versions. |
| 10 | 2026-12-05 | Source images: Wikimedia Commons "Quality images" (open licences per file) | DIV2K, COCO, ImageNet | DIV2K is academic-only; COCO images are often not clean; ImageNet requires research registration. See `dataset-engineering.md` §1. |
| 11 | 2026-12-05 | Group-aware split by photographer | split by source image | Commons authors often upload series of the same scene; per-image splits would leak scenes across partitions. |
| 12 | 2026-12-05 | All generated samples stored in one lossless format | keep compressed samples as JPEG | A per-label container format would leak the compression label to any feature that reads file metadata. |
| 13 | 2026-12-05 | Feature engine in `ml/features`, imported by the backend; backend package scaffolding moved to Phase 4 | `backend/src/pixeliq/cv` as planned in Phase 0 | Phase 2 was specified as a feature engine under `ml/`. One implementation shared by training and serving still holds; the backend image will include `ml/features` and the decoder it uses. |
| 14 | 2026-12-05 | Phase 3 trains binary presence heads + a direct 3-class quality classifier; severity output open for Phase 4 | ordinal severity heads (decision #4) | The Phase 3 specification asked for presence and overall quality. **Resolved 2026-12-06 by #16.** |
| 15 | 2026-12-05 | scikit-learn only (HistGradientBoosting); no XGBoost, no SHAP | XGBoost + TreeSHAP | Neither was installed; scikit-learn's boosting and permutation importance cover the requirement without new dependencies. |
| 16 | 2026-12-06 | Six severity heads (0–3) beside the unchanged presence heads and quality classifier; multiclass and Frank & Hall ordinal decompositions compared, chosen on validation macro-averaged MAE | derive severity from presence probability | Decision #4. Severity is predicted from the features, never from a presence probability; presence and severity are separate outputs and may disagree (`model-training.md` §1). |
| 17 | 2026-12-06 | Test-split use is recorded in an append-only ledger (`ml/reports/test_evaluations.jsonl`); a new model on a used split requires a declared extension, and reports are numbered, never overwritten | overwrite `test_evaluation.json` | The severity heads were evaluated on a test split already used for presence and quality. The ledger and the disclosure in every report keep that visible (`model-training.md` §7). |
| 18 | 2026-12-06 | CV stays stratified on overall quality; HGB stays unweighted; final fit stays train-only | stratify on defect combination; class weights; refit on train+validation | Train-only audit (`ml/reports/training_audit.md`): the alternatives changed pooled out-of-fold AP by ≤ 0.003 and class weights cost ~5× training time; refitting would leave no held-out check of the frozen thresholds and calibrators. |
