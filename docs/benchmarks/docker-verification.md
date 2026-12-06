# Docker Compose verification record

Recorded runs of the Docker Compose deployment (`docs/deployment.md`). Each run lists what was executed and
what was observed. Nothing here was edited after the run.

## Environment

| | |
|---|---|
| Host | Windows 11, Docker Engine inside WSL2 (Docker Desktop not used) |
| WSL distribution | Ubuntu 24.04.3 LTS, kernel 6.6.87.2-microsoft-standard-WSL2 |
| Docker | Engine 29.10.1, Compose v5.8.1, Buildx v0.39.1, containerd v2.4.2 |
| Images | `pixeliq-backend:local` 895 MB, `pixeliq-frontend:local` 82.1 MB |

## Run 1: clean clone, no build cache (2026-12-06)

Commit `ae0b288` ("feat: add Docker Compose deployment"). A fresh `git clone` into the WSL file system, so
that nothing untracked (datasets, virtual environment, `.env`, local database) could reach the build.

```bash
git clone /mnt/c/Users/balak/PIXELIQ ~/pixeliq-clean && cd ~/pixeliq-clean
export COMPOSE_PROJECT_NAME=pixeliqclean PIXELIQ_HTTP_PORT=8081
docker compose build --no-cache --pull
docker compose up -d --wait
docker compose ps
bash scripts/docker-smoke.sh http://127.0.0.1:8081
docker compose down -v
```

Observed:

- Both images built from scratch: base images pulled, every Python wheel and npm package downloaded.
  `pip check` passed inside the build.
- `up --wait`: backend healthy, then frontend started and became healthy.
- Backend start-up log: `model release loaded: pixeliq-hist_gradient_boosting-20261205-1201ad5d (model sha256
  275dd294ccaf, feature fingerprint 4954989d7cd1)`, `database ready (schema version 1)`,
  `PIXELIQ 0.1.0 ready (env production)`.
- `scripts/docker-smoke.sh`: **16 passed, 0 failed** (exit code 0):

```
PASS  frontend and backend ready (GET /ready through nginx)
PASS  readiness reports the frozen model and feature fingerprint
PASS  GET /health
PASS  UI served (GET /)
PASS  client-side route served (GET /history)
PASS  model card reports the frozen model SHA-256
PASS  upload sample image -> 201
PASS  result has six defects, a quality score and a reliability status
PASS  stored result retrieved unchanged
PASS  history grew by one
PASS  invalid file -> 415 UNSUPPORTED_MEDIA_TYPE
PASS  17 MB upload refused by nginx: 413 FILE_TOO_LARGE (not 502)
PASS  unknown analysis id -> 404
--- restarting the containers
PASS  ready again after restart
PASS  result still stored after restart
PASS  history total unchanged by restart
16 passed, 0 failed
```

- `docker compose down -v` removed the containers, the network and the volume.

## Run 2: working tree, browser check (2026-12-06)

The same commit, built from `/mnt/c/Users/balak/PIXELIQ` and published on port 8080.

- `scripts/docker-smoke.sh`: 16 passed, 0 failed.
- Container users: backend uid 10001 (`pixeliq`), frontend uid 101 (`nginx`). Writing to the backend's root
  file system fails (read-only); `/app/data` is writable.
- Browser check against http://127.0.0.1:8080 (headless Chrome, 22 checks, all passed):
  - the analyse page renders, and the file input is reachable by keyboard;
  - uploads of `02_blur.png`, `08_compound.png` and `09_clean_second_source.png` each show a result with six
    defect cards, and severity is labelled uncalibrated on every card;
  - the invalid file shows the server's `UNSUPPORTED_MEDIA_TYPE` message and request id;
  - history lists the stored analyses; a saved result loads and says the image is not stored;
  - an unknown id shows a not-found state; the model page renders the release;
  - basic accessibility checks on every page at desktop and 390 px phone width.
- The browser console showed no JavaScript errors. The only failed requests were the intended 415 and 404.

## Run 3: final acceptance, clean clone of d730ce1 (2026-12-06)

Same environment as above. The clone was made inside WSL from the local repository. It was checked out at
`d730ce1`, the commit that adds observability, and had no local changes. `sha256sum` of the model gave
`275dd294…30bb`.

- `docker compose build --no-cache --pull` took 274 s. Then `docker compose up -d --wait` brought both
  containers up healthy. Image sizes: backend 896 MB, frontend 82.1 MB.
- `scripts/docker-smoke.sh`: **22 passed, 0 failed**. On top of Run 1's 16 checks, it covered:
  - a batch of two valid images and one invalid file (200; two stored, one 415 item);
  - a 54 MB batch, refused by nginx with 413;
  - `/metrics`, which is not reachable through nginx;
  - the backend's metrics, read inside the container, which counted the analyses, the batch and the failed files;
  - the backend's logs, which are JSON lines with request ids.
- **Offline run.** The backend image was started with `--network none` and a read-only root. Its only network
  interface was `lo`. A POST of `samples/images/02_blur.png` to `/api/v1/analyze` from inside the container
  returned 201: quality score 0.22, blur presence probability 1.0. This confirms that inference needs no
  network access.
- Browser check against http://127.0.0.1:8080, with headless Chrome: **27 checks, all passed**.
  - uploads of `02_blur.png`, `06_compression.png` and `09_clean_second_source.png`:
    - each showed six cards with severity labelled uncalibrated;
    - each showed a 16-tile regional map;
    - for `06_compression.png`, the presence/severity disagreement for blur was disclosed, not reconciled;
  - the invalid file showed `UNSUPPORTED_MEDIA_TYPE` with a request id;
  - the batch page showed four rows, one of them failed;
  - history, a saved result, an unknown id and the model page;
  - accessibility basics at desktop width and at 390 px;
  - no console errors.
- `docker compose down` removed the containers and the network. The named volume was kept, because it is
  shared with the working-tree stack (project name `pixeliq`). The clone was deleted afterwards.

## Not verified

- Docker Desktop, macOS and native Linux hosts.
- Running behind a TLS-terminating proxy.
- GitHub Actions: `.github/workflows/ci.yml` runs the same smoke test, but it has not run, because the repository has no remote.
