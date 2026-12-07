# PIXELIQ — Development Guide

Status: current · Last updated: 2026-12-06

How to install, run, configure and test the application. Commands are shown for Windows PowerShell from the
repository root; on Linux or macOS use `.venv/bin/python` instead of `.venv\Scripts\python` and `/` in paths.

---

## 1. Requirements

| Tool | Version used | Notes |
|---|---|---|
| Python | 3.11 (3.11.9) | One virtual environment at the repository root for the ML code and the backend (decision #9). |
| Node.js / npm | 24.18 / 11.16 | Frontend only. |
| Disk | about 1 GB | Python and npm dependencies. The frozen model release (`ml/artifacts/release/`) is in the repository. |

No GPU, no external AI service and no network access are needed at run time. Docker is not used (see §9).

## 2. Install

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r ml/requirements.txt -r backend/requirements.txt

cd frontend
npm ci
cd ..
```

The dataset (`ml/datasets/`, git-ignored) is **not** needed to run or test the application. It is only needed
to retrain or re-evaluate the model ([reproducibility.md](reproducibility.md), "Rebuilding the model").

## 3. Configuration

The backend reads `PIXELIQ_*` environment variables, or a `.env` file in the directory it is started from.
`cp .env.example .env` gives the defaults with explanations. Every value is validated at start-up; an invalid
value stops the server with a message.

| Variable | Default | Meaning |
|---|---|---|
| `PIXELIQ_ENV` | `development` | `development`, `production` or `test` (informational). |
| `PIXELIQ_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`. |
| `PIXELIQ_LOG_FORMAT` | `text` | `text` (readable lines) or `json` (one JSON object per line; access lines carry `request_id`, method, path, status and duration). Docker Compose sets `json`. |
| `PIXELIQ_DATABASE_URL` | `sqlite:///./data/pixeliq.db` | SQLite file; its folder is created on start-up. |
| `PIXELIQ_MODEL_DIR` | `ml/artifacts/release` | Frozen model release (§5). |
| `PIXELIQ_REFERENCE_PATH` | `ml/artifacts/reference/feature_reference.json` | Feature reference for evidence and the reliability rule (§5). |
| `PIXELIQ_REGIONAL_REFERENCE_PATH` | `ml/artifacts/reference/regional_reference.json` | Clean-training thresholds for the regional "unusual region" flags (`docs/regional-maps.md`). |
| `PIXELIQ_MAX_UPLOAD_BYTES` | `15728640` (15 MiB) | Upload limit, 1 KiB to 50 MiB. Bodies are refused while streaming. |
| `PIXELIQ_MAX_BATCH_FILES` | `10` | Files per batch request, 1 to 100. |
| `PIXELIQ_MAX_BATCH_BYTES` | `52428800` (50 MiB) | Combined size of a batch request, 1 KiB to 500 MiB; each file must also be within the upload limit. |
| `PIXELIQ_MAX_IMAGE_PIXELS` | `50000000` | Pixel limit, checked from the image header before decoding. |
| `PIXELIQ_MIN_IMAGE_SIDE` | `64` | Smallest accepted side (16 to 1024). |
| `PIXELIQ_MAX_ASPECT_RATIO` | `20` | Largest accepted long-to-short side ratio. |
| `PIXELIQ_ALLOWED_FORMATS` | `JPEG,PNG,WEBP,BMP` | Subset of these four; identified from the file contents. |
| `PIXELIQ_MAX_CONCURRENT_ANALYSES` | `2` | Analyses that run at the same time. |
| `PIXELIQ_MAX_WAITING_ANALYSES` | `4` | Requests that may wait for a slot; more are refused with 503 at once. |
| `PIXELIQ_QUEUE_TIMEOUT_SECONDS` | `15` | A waiting request gives up with 503 after this time. |
| `PIXELIQ_OPENCV_THREADS` | `1` | OpenCV threads (0 = OpenCV default), set once at start-up. |
| `PIXELIQ_INFERENCE_THREADS` | `1` | OpenMP threads for each model call (0 = scikit-learn's default, one per logical CPU). Outputs are identical either way; 1 avoids thread start-up cost on single-row predictions. |
| `PIXELIQ_CORS_ORIGINS` | `http://localhost:5173` | Comma-separated allowed browser origins; `*` is refused. |

Relative paths are resolved from the working directory, so **start the backend from the repository root**.
Unknown `PIXELIQ_` keys are ignored; check spelling.

Frontend build-time variables live in `frontend/.env` (see `frontend/.env.example`): `VITE_API_BASE_URL`
(default `/api/v1`) and `VITE_MAX_UPLOAD_BYTES` (client-side size check; keep it equal to the backend limit).
The dev server proxies to `http://127.0.0.1:8000`; set `PIXELIQ_API_TARGET` in the shell to change that.

## 4. Run

Two terminals, both starting at the repository root.

**Backend** (http://127.0.0.1:8000; OpenAPI UI at http://127.0.0.1:8000/api/v1/docs):

```powershell
.venv\Scripts\python -m uvicorn pixeliq.main:create_app --factory --app-dir backend/src --host 127.0.0.1 --port 8000
```

Start-up verifies the model release and feature reference, creates or checks the database, and logs
`PIXELIQ 0.1.0 ready`. `GET /ready` then returns 200. Use one worker process: each worker loads its own copy of
the model (about 200 MiB) and the admission limits apply per process.

**Frontend** (http://127.0.0.1:5173, proxies `/api`, `/health` and `/ready` to the backend):

```powershell
cd frontend
node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173
```

`npm run dev` is the same command; see §8 if npm scripts fail on your machine.

**Try it**: open http://127.0.0.1:5173, drop an image, select *Analyse image*; the result is stored and
appears under *History*. From the command line:

```powershell
curl.exe -F "file=@photo.jpg" http://127.0.0.1:8000/api/v1/analyze
curl.exe "http://127.0.0.1:8000/api/v1/analyses?limit=5"
```

**Production build of the frontend**: `node node_modules/typescript/bin/tsc -b` then
`node node_modules/vite/bin/vite.js build` writes static files to `frontend/dist/`. Serve them from any web
server that also forwards `/api/` (and optionally `/health`, `/ready`) to the backend on the same origin;
otherwise set `VITE_API_BASE_URL` to the backend URL and add the UI's origin to `PIXELIQ_CORS_ORIGINS`.
No such server configuration is included or tested in this repository.

## 5. Model artifacts

The backend serves exactly one frozen release and refuses to start if anything does not match:

| File | Checked |
|---|---|
| `ml/artifacts/release/model.joblib` | SHA-256 equals `freeze.json`; loads through the Phase 3 bundle loader. |
| `ml/artifacts/release/metadata.json` | SHA-256 equals `freeze.json`; run id, model version, feature schema version and feature fingerprint match the bundle and the running feature extractor; six defects, thresholds, severity levels 0–3 and quality classes present. |
| `ml/artifacts/release/freeze.json` | Marked frozen, with a successful reproduction check. |
| `ml/artifacts/reference/feature_reference.json` | Bound to the release by model SHA-256, version and fingerprint; covers all 60 features with finite ranges; evidence for all six defects. |

`model.joblib` is a pickle, and loading a pickle can execute code. Only load it from this repository's
release folder, whose checksum is verified first.

The feature reference is rebuilt (byte-identically) from the dataset's train and validation feature tables:

```powershell
.venv\Scripts\python -m ml.scripts.build_feature_reference
```

## 6. Database

SQLite through SQLAlchemy 2. Missing tables are created on start-up (`create_all`), after the checks below:

| Table | Contents |
|---|---|
| `pixeliq_schema` | One row: the schema version (currently 1). |
| `analyses` | One row per analysis: summary columns for listing and filtering (time, file name, format, size, image SHA-256, quality class and probability, detected and disagreement counts, reliability status, model version, feature fingerprint, processing time) and the full result as JSON. Indexes on `(created_at, id)`, quality class, reliability status, model version and image SHA-256. |
| `analysis_defects` | Six rows per analysis: presence probability, detected flag, severity level, agreement status. Unique per (analysis, defect); index on (defect, detected). |

- **Migrations**: none (decision #7); no migration tool is installed. Start-up therefore accepts only a new
  database (none of the three tables present) or one that records schema version 1 with matching columns.
  It refuses to start, and changes nothing in the file, when the database records another version, holds a
  table named `analyses` or `analysis_defects` without a `pixeliq_schema` version, has a table whose columns
  differ, or has an unreadable version table. To change the schema, bump `SCHEMA_VERSION` in
  `backend/src/pixeliq/db/models.py` and add a migration (Alembic is the intended tool) or start from a new
  database file. Tests: `backend/tests/test_api_history.py`.
- The database is opened with WAL journaling, `synchronous=NORMAL` and foreign keys on (tested: a defect row
  without its analysis is rejected, and deleting an analysis deletes its defect rows). Each analysis is
  written in one transaction; if the write fails, nothing is stored and the request returns 503 (tested).
- Database files (`*.db`, `-wal`, `-shm`, `data/`) are ignored by git; none is committed.
- Images and previews are never stored. To reset history, stop the server and delete `data/pixeliq.db`
  (and its `-wal` and `-shm` files).

## 7. Tests and checks

From the repository root:

```powershell
.venv\Scripts\python -m pytest                      # ML tests (ml/tests) and backend tests (backend/tests)
.venv\Scripts\python -m pytest backend/tests        # backend only (uses the real frozen model)
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m mypy                        # files are listed in pyproject.toml
# Coverage (pytest-cov, pinned in backend/requirements.txt); no coverage configuration or exclusions:
.venv\Scripts\python -m pytest --cov=ml --cov=pixeliq --cov-branch --cov-report=term-missing
```

From `frontend/` (the same commands as the npm scripts in `package.json`):

```powershell
node node_modules/typescript/bin/tsc -b --noEmit         # npm run typecheck
node node_modules/eslint/bin/eslint.js .                  # npm run lint
node node_modules/prettier/bin/prettier.cjs --check .     # npm run format:check
node node_modules/vitest/vitest.mjs run                   # npm test
node node_modules/typescript/bin/tsc -b; node node_modules/vite/bin/vite.js build   # npm run build
```

What the tests cover:

- **Backend** (`backend/tests`): start-up refusal for every tampered artifact; health and readiness; every
  upload error code; streaming and declared-size limits; the admission gate; API output equal to direct
  inference with the frozen model; the presence/severity agreement rule on real predictions; reliability
  conditions and the out-of-distribution rule; persistence across restarts; pagination with equal
  timestamps; rollback on a failed write; foreign keys and cascades; refusal of incompatible databases without
  changing them; the OpenAPI snapshot used by the frontend.
- **Frontend** (`frontend/src/**/*.test.ts(x)`, Vitest + Testing Library on real API fixtures): upload
  validation and drag-and-drop, the "Analyse again" guard and retry on transient errors; loading, error and
  empty states; the result summary (no confidence shown as accuracy) and detected-first defect order; result
  rendering with the disagreement disclosure; limited and out-of-distribution states; regional-map legend,
  opacity control and arrow-key tile navigation; history pagination, filters and order read from the URL; batch
  file list editing and the response-derived summary; unknown ids; the model page; the API client's error
  handling.
- The fixtures in `frontend/src/api/__fixtures__/` and the OpenAPI snapshot are real API responses. After an
  API change, regenerate them with `.venv\Scripts\python backend/scripts/export_frontend_contract.py`.

**Browser smoke test** (optional; needs Chrome or Edge, Node ≥ 22, and a running backend and frontend that
point at a throwaway database, because it stores analyses):

```powershell
cd frontend
node scripts/browser-smoke.mjs --base http://127.0.0.1:5173 --out ..\smoke-output `
  --valid C:\path\to\photo.png --invalid C:\path\to\broken.png
```

It uploads the images through the real UI, runs a batch, opens history, a saved result, an unknown id and the
model page, and checks every page at 1366 px, 820 px (tablet) and 390 px (phone) widths. Keyboard checks: the
file picker is reachable with Tab and its drop zone shows a focus ring, a new result takes the focus, and the
arrow keys move between regional-map tiles. It also checks that pages have their own browser title and basic
accessibility rules (alt text, labels, names, one `h1`, heading order, landmarks, unique ids, no horizontal page
scrolling), fails on console errors, and saves screenshots.

**Everything at once.** `bash scripts/verify.sh` (Git Bash on Windows, or Linux) runs ruff, mypy, pytest with
coverage, the integrity checks of the frozen artifacts (model SHA-256, feature fingerprint, and no change since
the Phase 2 and Phase 3 commits) and all frontend checks including the build; `--quick` skips coverage and the
build. GitHub Actions (`.github/workflows/ci.yml`) runs the same script on Ubuntu, then builds the Docker
Compose stack and runs `scripts/docker-smoke.sh`.

**Benchmark**: `.venv\Scripts\python backend/scripts/benchmark.py --out benchmark.json` measures load time,
start-up, per-stage latency, memory and concurrency on the current machine (`--quick` for a short run).

## 8. Troubleshooting

**`npm run …` fails with "The system cannot find the path specified."** npm puts the `node_modules\.bin`
folder of every parent directory on `PATH` for scripts. A `package.json` and `node_modules` in a parent folder
(for example the user's home folder) with a broken `node` shim break every npm script. Remove or repair that
parent installation, or run the tools directly with the commands in §7, which do not depend on `PATH`.

**Every Vitest file fails with "Vitest failed to find the current suite".** On Windows this happens when the
working directory's drive letter is lower case (`c:\…` instead of `C:\…`, for example after
`cd c:\users\…` in PowerShell or a terminal opened that way by an editor): Vitest then loads its runner
twice under two spellings of the same path. Change to the directory with an upper-case drive letter
(`cd C:\Users\…\PIXELIQ\frontend`) and run again.

**The backend refuses to start.** The log says which check failed: a changed model file (checksum), a feature
reference that does not belong to the release, a database with another schema version, or an invalid
setting. Relative paths are resolved from the working directory; start from the repository root.

**Oversized uploads and proxies (HTTP 502 instead of 413).** The backend rejects an upload whose declared
`Content-Length` exceeds the limit plus 64 KiB of multipart allowance with 413 `FILE_TOO_LARGE`, before
reading the body, and closes the connection. A proxy that is still streaming the body to the backend then
fails with `ECONNRESET` and can report 502 instead of the 413. The Vite dev proxy did this. `vite.config.ts` now
answers such requests itself with the same 413 `FILE_TOO_LARGE` envelope instead of forwarding them, using
`VITE_MAX_UPLOAD_BYTES` (default 15 MiB). It reads and discards the rest of the body first. Answering early
and closing the connection made the client lose the response in one of the verification runs. Smaller bodies are forwarded, and the backend applies its full
checks; a file just over the limit within the allowance receives the backend's own 413 through the proxy.
Keep `VITE_MAX_UPLOAD_BYTES` equal to `PIXELIQ_MAX_UPLOAD_BYTES`, and `VITE_MAX_BATCH_FILES` /
`VITE_MAX_BATCH_BYTES` equal to the batch limits (they only drive the client-side pre-checks).

The same applies to any production reverse proxy. Let it enforce the body limit itself and buffer request
bodies, so that the backend never closes a connection mid-upload. For nginx, for example:

```nginx
client_max_body_size 15424k;   # 15 MiB + 64 KiB, the backend's limit plus its multipart allowance
proxy_request_buffering on;    # default
```

nginx then answers oversized uploads with its own 413 (an HTML body, not the JSON envelope). Verified on
2026-12-06 through the dev proxy: 16 MiB upload → 413 from the guard (60 of 60 with curl, with and without
`Expect: 100-continue`, and 10 of 10 with `fetch`); 50 MiB → 413; 15 MiB + 1000 bytes → 413 from the
backend; a 1.7 MB image → 201. No production proxy configuration is shipped or tested
(`docs/architecture.md` §8).

## 9. Docker

`docker compose up --build -d` runs the backend and an nginx front end on http://127.0.0.1:8080. The front end
has a SQLite volume and the model mounted read-only. See `docs/deployment.md` for the configuration, the
security settings, backups and the verification script (`scripts/docker-smoke.sh`).
