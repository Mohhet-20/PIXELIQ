# PIXELIQ — Deployment (Docker Compose)

Two containers on one machine. `frontend` is unprivileged nginx serving the built UI; it forwards `/api/`,
`/health` and `/ready` to `backend`, which is FastAPI with the frozen model. SQLite history lives in a named
volume. The model release is mounted read-only.

```
browser ──► :8080 frontend (nginx, uid 101) ──/api, /health, /ready──► backend:8000 (uvicorn, uid 10001)
                 static UI, 413 for bodies > 15 MiB + 64 KiB                │
                                                                            ├─ /app/data            ← volume pixeliq-data (SQLite)
                                                                            ├─ /app/ml/artifacts/release   ← ./ml/artifacts/release (ro)
                                                                            └─ /app/ml/artifacts/reference ← ./ml/artifacts/reference (ro)
```

## 1. Requirements

- Docker Engine 24 or newer with the Compose plugin. Verified with Docker Engine 29.10.1, Compose v5.8.1,
  Buildx 0.39.1 and containerd 2.4.2 on Ubuntu 24.04 under WSL2.
- About 2 GB of disk for the images and build cache (measured: backend 895 MB, frontend 82 MB) and network access for the
  first build (Python wheels, npm packages, base images).

On Windows, run Docker inside WSL2 (Docker Engine from Docker's apt repository, with systemd enabled in
`/etc/wsl.conf`). Run the commands below from the repository folder, for example
`/mnt/c/Users/<you>/PIXELIQ`, or from a clone inside WSL.

## 2. Run

```bash
docker compose up --build -d       # builds both images, starts backend, waits until it is healthy, starts frontend
docker compose ps                  # both services "healthy"
```

Open http://127.0.0.1:8080. The API documentation is at http://127.0.0.1:8080/api/v1/docs.

```bash
curl -F "file=@samples/images/02_blur.png" http://127.0.0.1:8080/api/v1/analyze
bash scripts/docker-smoke.sh       # end-to-end check (below)
docker compose logs -f backend     # one line per request, with its request id
docker compose down                # stop; the history volume is kept
docker compose down -v             # stop and delete the history volume
```

## 3. What each container does

| | Backend | Frontend |
|---|---|---|
| Image | `backend/Dockerfile`, `python:3.11-slim-bookworm` | `frontend/Dockerfile`: `node:24-alpine` build stage, then `nginxinc/nginx-unprivileged:1.29-alpine` |
| Dependencies | `docker/requirements-backend.txt`: runtime pins only, each equal to the tested pin (checked by `backend/tests/test_deployment.py`); installed with `--no-deps` and verified with `pip check` | `npm ci` from `package-lock.json` |
| User | `pixeliq` (uid 10001); root filesystem read-only, `/tmp` in memory, all capabilities dropped, `no-new-privileges` | `nginx` (uid 101); all capabilities dropped, `no-new-privileges` |
| Writable | `/app/data` (volume) | nothing persistent |
| Health check | `GET /ready` returns 200: model verified and loaded, database usable | `GET /nginx-health` |
| Published port | none (reachable only from `frontend`) | `127.0.0.1:8080` |

- **Model mounting.** `ml/artifacts/release` and `ml/artifacts/reference` are bind-mounted read-only. At
  start-up the registry checks the model SHA-256 (`275dd294…30bb`), the freeze record, the feature schema
  version and fingerprint, and the reference's model binding. If any check fails, the backend refuses to start
  and stays unhealthy, and `frontend` does not start.
- **Upload limit.** nginx refuses bodies over `PIXELIQ_PROXY_MAX_BODY` (default `15424k`, the backend's 15 MiB
  plus its 64 KiB multipart allowance) with the API's JSON `FILE_TOO_LARGE` envelope. The batch route has its own
  limit, `PIXELIQ_PROXY_MAX_BATCH_BODY` (default `51264k`). It buffers request
  bodies, so the backend never closes a connection mid-upload; otherwise the response would be 502
  (`docs/development.md` §8).
- **Request ids.** nginx sends `X-Request-ID` (its `$request_id`). The backend logs it and returns it in the
  response and in every error body.
- **Security headers** on the UI: `Content-Security-Policy` (`default-src 'self'`), `X-Frame-Options: DENY`,
  `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`. The nginx version is not disclosed.
- **One backend worker.** Each worker would load its own model copy (about 200 MiB). The admission limits
  (2 running, 4 waiting) apply per process.

## 4. Configuration

Compose reads an optional `.env` file next to `compose.yaml` (see the "Docker Compose" section of
`.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `PIXELIQ_HTTP_BIND` / `PIXELIQ_HTTP_PORT` | `127.0.0.1` / `8080` | Where the UI is published. Use `0.0.0.0` only behind a firewall and TLS (no authentication exists). |
| `PIXELIQ_LOG_LEVEL` | `INFO` | Backend log level |
| `PIXELIQ_LOG_FORMAT` | `json` | Backend log format: JSON lines (`docker compose logs backend`) or `text` |
| `PIXELIQ_MAX_UPLOAD_BYTES` | `15728640` | Backend upload limit. If you change it, set `PIXELIQ_PROXY_MAX_BODY` to the limit + 64 KiB, in KiB, and rebuild the frontend with `VITE_MAX_UPLOAD_BYTES` equal to the limit. |
| `PIXELIQ_PROXY_MAX_BODY` | `15424k` | nginx body limit |
| `PIXELIQ_MAX_BATCH_FILES` / `PIXELIQ_MAX_BATCH_BYTES` | `10` / `52428800` | Batch limits (`docs/api-contract.md` §3.4). If you change the byte limit, set `PIXELIQ_PROXY_MAX_BATCH_BODY` to it + 64 KiB, in KiB. |
| `PIXELIQ_PROXY_MAX_BATCH_BODY` | `51264k` | nginx body limit for `/api/v1/analyze/batch` (read timeout 600 s) |
| `PIXELIQ_RATE_LIMIT` | `off` | `on` limits each client address on `POST /api/v1/analyze` and `/analyze/batch`; excess requests get `429` with code `RATE_LIMITED` and `Retry-After: 60`. Behind another proxy, or with Docker's userland proxy, every client can appear as one address, so the limit is shared. |
| `PIXELIQ_RATE_LIMIT_RPM` / `PIXELIQ_RATE_LIMIT_BURST` | `30` / `10` | Requests a minute per address, and how many may arrive at once above that rate. Used only when the limit is on. |
| `PIXELIQ_MAX_CONCURRENT_ANALYSES` / `PIXELIQ_MAX_WAITING_ANALYSES` | `2` / `4` | Admission gate |

The image sets `PIXELIQ_ENV=production`, `PIXELIQ_DATABASE_URL=sqlite:////app/data/pixeliq.db`,
`PIXELIQ_MODEL_DIR`, `PIXELIQ_REFERENCE_PATH` and `PIXELIQ_REGIONAL_REFERENCE_PATH`. All other settings keep their defaults
(`docs/development.md` §3).

## 5. Data

- **Back up:** `docker compose stop backend`, then
  `docker run --rm -v pixeliq_pixeliq-data:/data -v "$PWD":/backup alpine tar czf /backup/pixeliq-data.tgz -C /data .`,
  then `docker compose start backend`.
- **Schema changes.** There are no migrations. A database written by another schema version makes the
  backend refuse to start (`docs/development.md` §6). Start with a new volume (`docker compose down -v`) or
  migrate the file explicitly.
- Images are never stored; only results.

## 6. Verification

`scripts/docker-smoke.sh` runs against the running stack and checks:
- readiness;
- the model SHA-256 and the feature fingerprint;
- the UI and a client-side route;
- an upload, its retrieval and history;
- the invalid-file 415 and the oversized-upload 413 (from nginx, as JSON);
- an unknown id (404);
- a batch of two valid images and one invalid file (200; two stored, one item `UNSUPPORTED_MEDIA_TYPE`) and an
  oversized batch (413 from nginx, as JSON);
- that `/metrics` is not reachable through nginx, and that the backend's metrics (read inside its container)
  counted the analyses, the batch and the failed files;
- that the backend logs are JSON lines carrying request ids;
- after `docker compose restart`, that the result and the history total survived.

**Logs and metrics.** `docker compose logs backend` shows one JSON object per line: `time`, `level`,
`logger`, `message`, and on access lines (`pixeliq.access`) `request_id`, `method`, `path`, `status` and
`duration_ms`. A client can send `X-Request-ID` to correlate its own logs; the backend returns the id it used.
Process counters and latency percentiles (`docs/api-contract.md` §2):

```bash
docker compose exec -T backend python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/metrics').read().decode())"
```

They are in memory and reset on restart; there is no Prometheus endpoint or alerting.

Recorded runs, with the exact commands and output, are in `docs/benchmarks/docker-verification.md`.

`python3 scripts/docker_latency.py http://127.0.0.1:8080 <image> 30` measures the server's stage timings in a
running stack, using the standard library only. Each request is stored in the history.

## 7. Not covered

- **No TLS and no authentication.** Put the stack behind a TLS-terminating proxy, and do not expose it to
  untrusted networks (`docs/architecture.md` §7).
- **Single host only.** No orchestration and no image registry. Images are built locally.
- **Docker on Windows.** Docker Desktop was not used or tested; the verified setup is Docker Engine inside
  WSL2.
