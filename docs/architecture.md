# PIXELIQ — System Architecture

Status: implemented · Last updated: 2026-12-06

This document describes the system as built. The Phase 0 plan is preserved in Git history; every deviation
from it is recorded in the decision log (§10) with its reason.

---

## 1. Purpose and scope

PIXELIQ accepts an uploaded image and returns a quality assessment produced locally by a frozen model:

- **Six defect assessments**: blur, underexposure, overexposure, noise, compression artifacts, and
  corruption or severe degradation. Each has two independent ML outputs: a **calibrated presence
  probability** with a frozen decision threshold, and a **severity level** 0–3 with uncalibrated scores.
- An **overall quality class** (ACCEPTABLE / DEGRADED / DEFECTIVE) from a separate, calibrated classifier.
- A **presence/severity agreement status** per defect. When the two models disagree, both outputs are shown
  unchanged and the disagreement is reported.
- **Measurements**: the 60 deterministic image features, each with its training range, and per-defect
  evidence (the head's most important features against the training distribution).
- A **reliability status** (supported / limited / out of distribution) from a rule against the training data.
- Stored history of results (never the images).

Out of scope: semantic defects ("scratch on a product", "face out of focus"), aesthetic judgement, any
external AI or vision API, authentication. Localised "potential defects" (clipped or crushed regions, regions
far less sharp than the rest of the image) are reported as rule-based per-tile measurements, not learned
detections (`regional-maps.md`).

---

## 2. Processing pipeline

```
 Browser (React)            drag-and-drop or file picker; client-side type and size check
   │  multipart POST /api/v1/analyze
   ▼
 [api/middleware]           request id; body-size limit enforced while streaming (413)
   ▼
 [api/analyze]              admission gate (bounded running + waiting; 503 when full); size re-check
   ▼
 [ml.features]              strict decode (magic bytes, pixel limit from header, truncation = error,
   │                        EXIF orientation, alpha over white) → canonical image (long side ≤ 1024 px)
   │                        → 60 features + input metadata, or a stable error code (4xx)
   ▼
 [pixeliq/ml/registry]      frozen bundle .predict(): 6 presence heads (+ calibrators, thresholds),
   │                        6 severity heads, quality classifier (+ calibrator); non-finite output = 500
   ▼
 [pixeliq/ml/reliability]   training-range rule + input conditions → supported / limited / out_of_distribution
   ▼
 [services/analysis]        agreement per defect, evidence and limitations, typed AnalysisResult
   ▼
 [db/repository]            one transaction: analyses row + six analysis_defects rows (rollback → 503)
   ▼
 [api/schemas]              201 + Location; GET /api/v1/analyses[/{id}] read it back
```

Only `api/` imports FastAPI and only `db/` imports SQLAlchemy. Feature extraction is the Phase 2 code in
`ml/features`, imported unchanged, so training and serving use one implementation (decision #13).

---

## 3. Repository structure

```
PIXELIQ/
├── backend/
│   ├── requirements.txt           # pinned backend dependencies (install with ml/requirements.txt)
│   ├── scripts/                   # export_frontend_contract.py, benchmark.py
│   ├── src/pixeliq/
│   │   ├── main.py                # app factory + lifespan: verify and load model, open database
│   │   ├── api/                   # routers (health, analyze, history), middleware, errors, dependencies
│   │   ├── core/                  # settings, logging (request id), error types
│   │   ├── db/                    # ORM models, engine/session, repository
│   │   ├── ml/                    # release loader and verifier, feature reference and reliability rule
│   │   ├── schemas/               # Pydantic response models (the API contract)
│   │   └── services/              # analysis orchestration, admission gate, limitation texts
│   └── tests/                     # pytest against the real frozen model
├── frontend/
│   ├── scripts/browser-smoke.mjs  # headless-Chrome end-to-end smoke test (DevTools protocol)
│   └── src/
│       ├── app/                   # router, layout, query client
│       ├── api/                   # typed client, React Query hooks, types, OpenAPI snapshot, fixtures
│       ├── components/ui/         # Badge, Section, ProbabilityBar, loading/error/empty states
│       ├── features/analysis/     # upload, result view, defect cards, reliability, features, detail page
│       ├── features/history/      # history list with filters and pagination
│       ├── features/model/        # model card page
│       ├── lib/                   # formatting, colour tones, upload checks
│       └── test/                  # Vitest setup and helpers
├── ml/                            # Phases 1–3: dataset, features, training, evaluation (unchanged in Phase 4)
│   ├── reference/                 # Phase 4: builds the feature reference from train/validation features
│   └── artifacts/
│       ├── release/               # frozen model bundle (committed)
│       └── reference/             # feature_reference.json bound to the release (committed)
├── docs/
├── .env.example
└── README.md
```

---

## 4. Module responsibilities

### 4.1 `ml.features` — measurements (Phase 2, unchanged)

`extract_features_from_bytes(data, PreprocessingConfig) -> ExtractionResult`: a complete, finite, ordered
60-feature vector with input metadata, or a stable error code. Definitions: `docs/feature-extraction.md`.

### 4.2 `pixeliq/ml` — the frozen release

- `registry.load_release(dir)` verifies `freeze.json` (frozen, reproduction passed), the SHA-256 of
  `model.joblib` and `metadata.json`, loads the bundle with the Phase 3 loader, and checks that run id, model
  version, feature schema version and fingerprint agree with the bundle and the running extractor, and that
  the six defects, thresholds, severity levels 0–3 and quality classes are present. Any failure raises
  `ModelLoadError` and the server does not start.
- `reliability.load_reference(path, release)` loads `feature_reference.json`, refuses one that belongs to a
  different release (model SHA-256, version, fingerprint) or does not cover all 60 features and six defects,
  and provides `assess(vector, metadata)` (§6).

### 4.3 `services/`

- `analysis.Analyzer.analyze(bytes, filename)`: extraction → inference → finite check → reliability →
  `AnalysisResult`. Maps extractor error codes to API errors. Computes each defect's agreement status from
  the two outputs without changing either.
- `limits.AnalysisGate`: at most `max_concurrent` analyses run; at most `max_waiting` more wait up to
  `queue_timeout_seconds`; anything else is refused at once with `SERVICE_BUSY`. No unbounded queue.
- `limitations`: fixed per-defect limitation texts with figures from the evaluation reports.

### 4.4 `db/`

SQLAlchemy 2 with SQLite (WAL, foreign keys on). `analyses` keeps summary columns for listing and filtering
plus the full result JSON; `analysis_defects` keeps one row per defect for filtering. A `pixeliq_schema` row
records the schema version, and a mismatch stops start-up (decision #26). Details: `docs/development.md` §6.

### 4.5 `api/`

Thin routers. The analysis route is synchronous, so FastAPI runs it in its thread pool and the event loop
stays free. The model, reference, database and gate are created once in the lifespan and injected as
dependencies. Errors share one envelope with stable codes (`docs/api-contract.md` §7). OpenCV's thread count
is set once at start-up.

### 4.6 Frontend

React 19, TypeScript, Vite, Tailwind CSS 4, TanStack Query, React Router. Screens: Analyse (upload, preview,
result), Batch, History (filters, newest or oldest first, pagination, all kept in the URL; a table on wide
screens, a card list on phones), Saved analysis, Model. The API types mirror the backend schemas, and the tests
run against real API responses (`frontend/src/api/__fixtures__`). The UI does not compute predictions; it
displays the response and labels each part by its source.

A result opens with a summary (quality class, score, the classifier's probability for that class, detected
defects with severity, reliability status) that repeats only values from the response and states that
probabilities are model outputs, not guarantees. The regional map has a colour legend on the clean-training
range, an opacity control over the uploaded image, and tiles that can be inspected with the arrow keys (one tab
stop for the whole map). There is no upload or analysis progress bar: the API answers only when the analysis is
complete, so the UI shows elapsed seconds instead. A file whose result is on screen can be resubmitted only
with an explicit "Analyse again"; transient failures (network, 429, 5xx) offer a retry, rejected files do not.

---

## 5. Kinds of output

Every part of a result carries its source, and the UI renders each source differently.

| Output | `source` | Confidence shown | Example |
|---|---|---|---|
| Presence per defect | `ml_model` | calibrated probability + frozen threshold | blur 99.0 %, threshold 49.1 %, detected |
| Severity per defect | `ml_model` | uncalibrated scores (`calibrated: false`), shown as a ranking | blur: severe |
| Overall quality | `ml_model` | calibrated class probabilities | DEGRADED 67.6 % |
| Agreement | derived rule | none | `severity_without_presence` |
| Sensitivity per defect | `ml_model` | calibrated probabilities of perturbed inputs; labelled non-causal | blur: all evidence at no-blur medians → −28.4 pp |
| Evidence and features | `measurement` | none (deterministic) | `sharp_gradient_p99 = 18.49` vs training p05–p95 |
| Reliability | `reference` | none; a rule, not a probability | supported, 0 of 60 features outside range |
| Regional maps and flags | `measurement` | none; flags are thresholds from clean training images | brightness tile (2, 2) = 247.8 > 245.4: "unusual" |
| Rejection | error code | none | `IMAGE_DECODE_FAILED` (no result) |

---

## 6. Uncertainty and out-of-distribution handling

The models were trained on 4,628 synthetic images: all PNG, RGB, long side 1024 px, short side 486–1024 px,
aspect ratio up to 2.107, 5 grayscale, none with transparency or several frames. The reliability rule uses
only this training data and the validation split:

1. **Feature ranges**: for each of the 60 features, the 0.5th–99.5th percentile on the training split.
2. **Count rule**: an image is `out_of_distribution` when at least k features fall outside their ranges.
   k = 10 is the smallest value whose flag rate on the validation split is ≤ 1 % (observed 0.81 %;
   training 0.78 %). A single feature outside its range is common (16.8 % of validation images), so it is not
   treated as a signal.
3. **Input conditions** from the image metadata: `below_training_resolution`,
   `aspect_ratio_outside_training`, `grayscale_image`, `transparency`, `multiple_frames` and
   `jpeg_quality_between_training_bands` (decision #38) make the status `limited`; `downscaled_for_analysis`
   and `webp_compression` are informational.

This distinguishes four cases. Supported input gets `supported`. An unusual but valid image gets `limited` or
`out_of_distribution`, with the reasons listed. Unsupported input (not an image, truncated, too small or too
large) is rejected with an error and never produces a result. Low-quality but valid input is reported
through the defect and quality outputs, normally with `supported` status, because degraded images are what
the models were trained on.

What the rule is not: it is not a probability, and its ability to catch images on which the models are wrong
has not been measured. No labelled real-world or out-of-distribution set exists to measure it. Observed
behaviour: uniform random noise and a flat grey image are flagged `out_of_distribution`; the dataset's test
images, including severely degraded ones, are `supported`. The distribution-shift stress test
(`ml/reports/stress_test.md`, `docs/calibration-and-reliability.md`) shows the rule's main gap: haze, colour
cast, vignetting, gamma 1.8 and WebP q40 applied to the 90 clean validation images were flagged on none of
them (over-sharpening on 24 %), while the models' outputs changed substantially. The reference is rebuilt byte-for-byte by
`ml.scripts.build_feature_reference`.

---

## 7. Security and reliability

| Threat or failure | Control | Evidence |
|---|---|---|
| Oversized upload | `PIXELIQ_MAX_UPLOAD_BYTES` (15 MiB): a declared `Content-Length` over the limit is refused before reading; chunked bodies are counted and cut off; the route re-checks the file size | Tests for both cases; e2e 16 MiB upload → 413 |
| Decompression bomb | Pixel limit (50 MP) checked from the header before decoding; Pillow bomb warnings are errors | e2e: a PNG declaring 12000×12000 → 422 `IMAGE_TOO_LARGE_PIXELS` |
| Malformed or hostile file | Strict decode; truncated data is an error, never guessed; every decoder error maps to a 4xx code | Tests; e2e truncated PNG → 422, random bytes → 415 |
| Spoofed extension or MIME type | Format from magic bytes and the decoder only; allow-list JPEG/PNG/WebP/BMP | Test: PNG named `.jpg`; e2e text file named `.jpg` → 415, GIF → 415 |
| Path traversal / overwrite | Client file names are only display text (sanitised, length-capped); nothing is written to disk from a request except the multipart spool, which Starlette deletes | Filename test; e2e: no temporary files left after 10 uploads |
| Model tampering | Checksums verified at start-up; no API endpoint writes or replaces artifacts (only `POST /analyze` writes, and only to the database) | Five tamper tests refuse start-up; OpenAPI lists only GET routes besides `/analyze`; `PUT /api/v1/model` → 405 |
| Untrusted pickle | The bundle is a joblib pickle: loaded only from the configured local directory after the checksum check | — |
| Resource exhaustion | Admission gate (2 running + 4 waiting, 15 s wait), upload bytes read into memory only once a running slot is held, OpenCV 1 thread, image limits bound each analysis | `test_busy_service_refuses_instead_of_queueing` (a full gate answers 503 `SERVICE_BUSY` at once, without queueing); `test_api_batch.py` (the same refusal per file in a batch) |
| Partial writes | One transaction per analysis; failed write → rollback and 503; failed analysis → nothing written | Tests (atomic failure, DB failure); e2e: 6 refused requests left no rows |
| SQL injection | ORM and bound parameters only | — |
| Cross-origin abuse | CORS allow-list, no wildcard, GET/POST only | e2e: foreign origin gets no `Access-Control-Allow-Origin`, preflight 400 |
| Information leakage | Stable error codes; stack traces only in logs; tests assert no traceback or path in error bodies | Tests |
| Invalid input parameters | Pydantic validation (limit 1–100, offset ≤ 10⁶, enums, UUID ids) → 422 | Tests; e2e `limit=1000` → 422 |

Not provided, and needed before exposure beyond a trusted network: authentication, rate limiting per client,
TLS, security headers (CSP, `X-Content-Type-Options`), a connection limit in front of uvicorn
(`--limit-concurrency` or a reverse proxy), and a time limit on a running analysis (CPU-bound library code
cannot be interrupted; the image limits bound its duration instead). The system has not had an external
security review.

The Docker deployment's nginx can limit analysis requests per client address (`PIXELIQ_RATE_LIMIT=on`;
429 `RATE_LIMITED`). It is off by default, keyed on the address nginx sees, and therefore not a substitute
for authentication ([deployment.md](deployment.md) §4).

---

## 8. Deployment

**Docker Compose** (`compose.yaml`, `docs/deployment.md`) runs two containers:
- `backend`: uvicorn with one worker. Non-root (started as UID 10001), read-only root filesystem, no
  capabilities, health check on `/ready`. The image contains the model release and feature reference; Compose
  also bind-mounts the working tree's copies read-only over them. SQLite lives in the `pixeliq-data` volume.
- `frontend`: unprivileged nginx serving `frontend/dist`. It forwards `/api/`, `/health` and `/ready` to the
  backend and enforces the upload limit itself (limit + 64 KiB), with request buffering, so oversized uploads
  get a JSON 413 instead of a 502. It sets security headers (CSP, frame denial, nosniff) and is the only
  published port (`127.0.0.1:8080`).

`scripts/docker-smoke.sh` verifies a running stack end to end, including restart persistence. For local
development, the two processes run directly (`docs/development.md` §4); the Vite dev server forwards the API in
the same way.

Not provided: TLS, authentication, multiple hosts, an image registry.

---

## 9. Performance

No latency, throughput or memory figures are published: they depend on the machine and on its power state
(on the development laptop, every stage was several times slower on battery than on mains power). Two scripts
measure them on the hardware at hand:

- `backend/scripts/benchmark.py` launches a real server process with a temporary database and generated
  images. It reports model load time, start-up until `GET /ready` answers, end-to-end `POST /api/v1/analyze` latency
  per image size and format with the server's per-stage timings (decode, features, inference), memory after
  start-up and at peak, and throughput and refusals under concurrent clients. Run
  `python backend/scripts/benchmark.py --out benchmark.json` from the repository root; `--quick` gives a short
  run.
- `scripts/docker_latency.py` measures a running deployment from the stage timings each analysis reports:
  `python3 scripts/docker_latency.py http://127.0.0.1:8080 samples/images/02_blur.png 30` sends 3 warm-up and
  30 timed requests. Each request is stored in the deployment's history.

Model calls use one OpenMP thread by default (`PIXELIQ_INFERENCE_THREADS`, decision #36). That is faster for
one image at a time and does not change any output.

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
| 19 | 2026-12-06 | Presence, severity and quality are separate outputs; no engineered score; no `decision` or `scoring` service | Engineered aggregation into a score (#5) | Aggregation weights would be invented without a ground-truth score. The trained quality classifier already gives a calibrated overall class. Severity is labelled `calibrated: false`. (A score derived from the classifier alone was added later: #30.) |
| 20 | 2026-12-06 | `GET /health` (liveness) and `GET /ready` (model + database) at the root | `/api/v1/health` only | Supervisors probe them without knowing the API version; readiness must fail when the model or database is unusable. |
| 21 | 2026-12-06 | Presence/severity disagreement is reported per defect, never reconciled | Override one head with the other | The heads are independent models; forcing agreement would hide model error. Both outputs are shown unchanged with an agreement status. |
| 22 | 2026-12-06 | No rule-based regional "potential visual defects" | Threshold rules on regional statistics (Phase 0 §1) | No labelled data exists to choose or validate the thresholds; they would be invented. Requirement #7 is covered by the compression and corruption heads only. Still in force for *defect* rules; regional maps with clean-training "unusual" flags, which make no defect claim, were added later (#32). |
| 23 | 2026-12-06 | Evidence = the head's top features by global validation permutation importance, with training percentiles without and with the defect; no per-prediction contributions | Per-prediction attributions (SHAP) | SHAP is not installed (#15); a global importance labelled as global is honest, a per-image attribution would need a method that was never validated. |
| 24 | 2026-12-06 | Out-of-distribution rule: count of features outside the training 0.5–99.5 % range ≥ k, k chosen on validation (≤ 1 % flag rate), plus input conditions from the training data's properties | Distance-based detector, confidence thresholds | Built from train/validation only, reproducible, and explainable. Presented as a rule, not a probability; its detection ability is unmeasured (no OOD-labelled data). |
| 25 | 2026-12-06 | Truncated or malformed files are rejected (422), not analysed under a tolerant decoder | Tolerant decode plus an integrity finding (Phase 0 §7) | Phase 2's extractor rejects them by design; analysing partially decoded pixels would produce predictions on invented content. |
| 26 | 2026-12-06 | Images and previews are never stored; a schema-version row is checked at start-up instead of Alembic migrations | WebP previews; Alembic (#7) | Fewer stored-payload risks and no image retention. One schema version exists; the check prevents reading a database written by another version. |
| 27 | 2026-12-06 | Bounded admission gate (2 running, 4 waiting, 15 s) with immediate 503 `SERVICE_BUSY`; OpenCV 1 thread | Unbounded thread-pool queueing | Feature extraction is CPU- and memory-heavy (Phase 2); an unbounded queue would grow latency and memory without limit. |
| 28 | 2026-12-06 | No Docker deliverable | Dockerfiles + Compose (Phase 0 §8) | Docker is not installed on the development machine, so nothing could be built or tested; shipping untested container files was rejected. Superseded by #31 once Docker Engine was installed in WSL2. |
| 29 | 2026-12-06 | No chart library or Playwright in the frontend; browser checks use a dependency-free DevTools-protocol script against installed Chrome/Edge | recharts, @playwright/test (Phase 0 stack) | The result view needs bars and tables only. Playwright would add a large dependency and a browser download; the script drives the real browser already installed. |
| 30 | 2026-12-06 | *Superseded by #37.* Overall quality score = 100 × calibrated P(ACCEPTABLE) from the quality classifier, derived on read for older results | No score (#19); a weighted defect aggregate | A number the assessment asks for, with no invented weights: it is the existing calibrated probability on a 0–100 scale. Labelled as a model output (synthetic calibration), not a perceptual rating. |
| 31 | 2026-12-06 | Docker Compose: non-root backend with a read-only root filesystem, model bind-mounted read-only, SQLite in a named volume; unprivileged nginx serving the UI and forwarding the API with its own body limit | Baking the model into the image; publishing the backend port; Docker Desktop | The registry verifies the mounted artifacts' checksums, so mounting keeps one copy of the frozen files without weakening integrity. A single published port avoids CORS. nginx owns the body limit so oversized uploads return 413, not 502. Verified with Docker Engine in WSL2 (`docs/deployment.md`). The model part is superseded by #39. |
| 32 | 2026-12-06 | Regional measurement maps (per-tile Phase 2 measurements) and "unusual region" flags at the 1st/99th percentile of clean training images, returned as optional `regions` | Learned localisation (Grad-CAM-style saliency); new features in the model; flags from degraded images | The model has no spatial output and no labelled local defects exist, so any "defect heatmap" would be invented. The maps reuse the feature code (their aggregates equal the model's features), leave the schema, fingerprint and model untouched, and the flags are calibrated only as far as the data allows: false-alarm rates on clean images. Sensitivity is reported; localisation was later measured on synthetic local defects (`docs/regional-maps.md` §3a). |
| 33 | 2026-12-06 | Synchronous batch endpoint: files analysed sequentially, each through the existing admission gate and stored in its own transaction; per-file outcome, HTTP 200 | Background jobs with a queue and polling; analysing the files in parallel; all-or-nothing storage | Reuses the single-image path unchanged and keeps the concurrency limits meaningful (a batch holds at most one slot). With 10 files of typical size a batch finishes in seconds, so a job system would add state without need. Per-file results match how users read a batch: one bad file must not discard nine good results. |
| 34 | 2026-12-06 | Per-image explanation by controlled perturbation of each head's evidence features (to the training no-defect median), plus a validation failure gallery | SHAP / TreeSHAP values; LIME; per-image explanations over all 60 features | Uses only the frozen bundle's public probability call, so it explains exactly the deployed model without new dependencies or artifacts. Limited to the evidence features already shown, so the UI stays readable. Wording and limits (correlated features, unrealistic vectors, baseline choice) are stated next to every table (`docs/explanations.md`). |
| 35 | 2026-12-06 | Observability without new dependencies: JSON log lines with request ids, in-process counters at `GET /metrics` (internal, not proxied); one verification script shared by developers and GitHub Actions | Prometheus client and exporter; OpenTelemetry; separate CI-only commands | The service is a single process on one host; JSON logs and a small JSON snapshot cover debugging and capacity questions without another moving part. Keeping metrics off the public proxy avoids disclosing load and versions. One script means CI cannot check less than a developer does, and it includes the frozen-artifact integrity checks. |
| 36 | 2026-12-06 | Limit OpenMP to one thread around model calls (`PIXELIQ_INFERENCE_THREADS`, default 1) | scikit-learn's default (one thread per logical CPU); retraining smaller models; batching requests | A single-row prediction through 13 models spent most of its time starting OpenMP threads. The limit changes scheduling only: outputs are identical on every sample image (tested), and the frozen model is untouched. Median inference time fell several-fold in an in-process A/B comparison, and concurrent analyses no longer oversubscribe the CPU. |
| 37 | 2026-12-06 | Overall quality score = 100 × P(ACCEPTABLE) + 50 × P(DEGRADED): the expected quality class (ACCEPTABLE 100, DEGRADED 50, DEFECTIVE 0) from the calibrated classifier; results stored with #30 are re-scored on read | keep #30; a weighted defect aggregate; a learned regressor | Under #30 every DEGRADED and DEFECTIVE image scored about 0–2, so a mild blur and a destroyed file looked the same (validation: DEGRADED vs DEFECTIVE ROC-AUC 0.59; Spearman with the true class 0.56; 38 % of scores outside the predicted class's third of the scale). The ordinal score keeps clean images near 100 and gives 0.95, 0.85 and 3 % (`ml/reports/quality_score.md`). It costs some separation of ACCEPTABLE from the rest (ROC-AUC 0.992 → 0.967), so `P(ACCEPTABLE)` stays visible. The weight 50 is a chosen equal spacing, not measured; the model, its calibration and the class decisions are unchanged. |
| 38 | 2026-12-06 | Reliability condition `jpeg_quality_between_training_bands` (warning, status `limited`) when the upload's luminance quantisation table lies between the libjpeg tables of quality 88 and 45; a note on the compression card; no prediction changes | Retraining with the 46–87 range labelled (needs a labelling decision, invalidates the frozen test evidence); an info-level note only; hiding the compression result | All 58 phone photographs (WhatsApp, q75) were `supported` although their quality never occurred in training. On real JPEG uploads of validation images the compression head and the quality class change strongly across 46–87 (`ml/reports/jpeg_reliability.md`), so the status should say so. The tables are read from the file, exactly for libjpeg encoders; the edges come from `ml/configs/dataset.toml`, not from tuning. Predictions are unchanged. |
| 39 | 2026-12-07 | Hosted deployment: the backend image on Render (Docker, `render.yaml`), the UI as static files on Vercel (`frontend/vercel.json`). The frozen release and reference are copied into the image; an entrypoint that, only when started as root, hands `/app/data` to UID 10001 and drops root (`setpriv`, no new privileges) before the server starts; optional in-process rate limit and switches for `/metrics` and the API docs | Keep mounting the model (#31); a separate Render-only Dockerfile; running the service as root on the platform; nginx in front of the backend on the platform | A platform cannot bind-mount files from the repository, and the existing image exited at start-up without the model. Copying the files changes where they come from, not how they are trusted: the registry still verifies the SHA-256, freeze record and fingerprint and refuses to serve otherwise, and Compose keeps its read-only mounts. Render does not document the owner of a mounted disk, and a root-owned `/app/data` stopped the service (`unable to open database file`); the entrypoint fixes ownership without running the server as root, and Compose still starts the container as 10001 with no capabilities. Without nginx, the backend limits analysis requests itself (per client, plus a global ceiling, since the client address comes from forgeable proxy headers) and `/metrics` is switched off. The 2 GB plan follows measured peaks: 860 MiB for one 50-megapixel upload, 1235 MiB for two at once. |
