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

Commit `21a0ebf` ("feat: add Docker Compose deployment"). A fresh `git clone` into the WSL file system, so
that nothing untracked (datasets, virtual environment, `.env`, local database) could reach the build.

```bash
git clone /mnt/c/<path-to>/PIXELIQ ~/pixeliq-clean && cd ~/pixeliq-clean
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

The same commit, built from the Windows working tree (mounted under `/mnt/c/...`) and published on port 8080.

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

## Run 3: final acceptance, clean clone of 69155ab (2026-12-06)

Same environment as above. The clone was made inside WSL from the local repository. It was checked out at
`69155ab`, the commit that adds observability, and had no local changes. `sha256sum` of the model gave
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

## Run 4: final submission check, clean clone of 613c98e (2026-12-06)

This run adds the inference thread limit (#36) and the final benchmark changes. Same procedure as Run 3,
with a clean clone, no local changes and the model SHA-256 `275dd294…30bb`.

- `docker compose build --no-cache --pull` took 838 s (the power state during the build was not recorded). Both containers came
  up healthy. Image sizes: backend 896 MB, frontend 82.1 MB.
- `scripts/docker-smoke.sh`: **22 passed, 0 failed**.
- Offline: the backend started with `--network none` had only the `lo` interface, and the analysis returned
  201.
- **Latency in the container** (`scripts/docker_latency.py`, 30 requests after 3 warm-up requests, mains
  power; raw output in [`docker-latency-2026-12-06.txt`](docker-latency-2026-12-06.txt)):

  | Image | Server processing median / p95 | Decode median | Inference median / p95 | Inference + decision median / p95 |
  |---|---|---|---|---|
  | `samples/images/02_blur.png` | 181 / 202 ms | 16.6 ms | 37.9 / 42.7 ms | 39.1 / 44.8 ms |
  | generated 4000×3000 JPEG (12 MP) | 316 / 328 ms | 107.5 ms | 39.5 / 42.1 ms | 41.4 / 43.9 ms |

  In Run 3, before the thread limit, the history showed 1.0–1.6 s of server time per analysis in this
  container.
- The WSL VM shut down between two steps while idle, and the containers restarted with it. The first latency
  attempt got 502 from nginx while the backend was starting. It was rerun after `/ready` returned 200 and the
  history was intact. A keep-alive process held the VM up for the rest of the run.
- Browser check: **27 checks, all passed**. The screenshots in [`../screenshots/`](../screenshots/) come from
  this run.
- Clean-up: `docker compose down` (the named volume was kept), the clones were deleted, and two empty anonymous
  volumes left by the offline containers were removed.

## Run 5: re-check after the real-world script change, clean clone of 7630264 (2026-12-06)

No file that goes into either image changed since 613c98e, so the images were built with the layer cache
(3 s). Model SHA-256 `275dd294…30bb`; `/ready` reported the feature fingerprint `4954989d…1119`.

- `scripts/docker-smoke.sh`: **22 passed, 0 failed**.
- **Latency in the container** (`scripts/docker_latency.py`, 30 requests after 3 warm-up requests, mains
  power; raw output in [`docker-latency-2026-12-06-run5.txt`](docker-latency-2026-12-06-run5.txt)).
  Inference + decision, median / p95:

  | Image | After the smoke test | Fresh stack, round 1 | Fresh stack, round 2 |
  |---|---|---|---|
  | `samples/images/02_blur.png` | 40.0 / **62.1** ms | 38.0 / **53.8** ms | 38.4 / 40.8 ms |
  | generated 4000×3000 JPEG (12 MP) | — | 37.8 / 41.5 ms | 38.9 / 41.5 ms |

  The 12 MP JPEG of the Phase 0 budget stayed below 50 ms at p95 in all three runs (Run 4 and the two rounds
  here). The medians are stable at 38–41 ms, but the p95 of the small sample exceeded 50 ms in two of four
  runs: with 30 requests, p95 is decided by one or two slow requests.
- The raw file for Run 4 (`docker-latency-2026-12-06.txt`) was cited in commit 13d15f9 but had not been
  written. Its content was restored verbatim from the recorded output of that run.
- Clean-up: `docker compose down` (named volume kept), clone deleted.

## Run 6: final regression, clean clone of 953f834, browser check on f49285f (2026-12-06)

Model SHA-256 `275dd294…30bb`; no local changes in the clone. The laptop was **on battery** throughout
(`Win32_Battery.BatteryStatus` = 1).

- **A first build attempt failed** after 25 s at the backend's `pip install … && pip check` step; its output
  was not kept, so the cause is unknown. `docker compose up` then started the previous images, so that
  attempt's smoke test does not count. A rebuild of the backend with the same inputs succeeded, and the run
  below was repeated from a fresh clone, stopping if the build failed.
- `docker compose build --no-cache --pull`: **910 s**, exit 0. Both containers healthy. Image sizes: backend
  896 MB, frontend 82.1 MB.
- `scripts/docker-smoke.sh`: **22 passed, 0 failed**.
- **Latency in the container**, on battery (raw output in
  [`docker-latency-2026-12-06-run6.txt`](docker-latency-2026-12-06-run6.txt)). Inference + decision, median / p95:

  | Image | Run 6 (battery) | Run 4 (mains) |
  |---|---|---|
  | `samples/images/02_blur.png` | 44.4 / **95.0** ms | 39.1 / 44.8 ms |
  | generated 4000×3000 JPEG (12 MP) | 45.6 / **58.7** ms | 41.4 / 43.9 ms |

  On battery the medians stay below 50 ms but the p95 does not; the < 50 ms goal is met on mains power only.
- The clone was then fast-forwarded to f49285f (the regional note now states the synthetic localisation
  result; no image input other than `backend/src` changed) and rebuilt with the cache (16 s). The smoke test
  passed again (22/22), and the API returned the new note.
- Browser check against http://127.0.0.1:8080, headless Chrome: **27 checks, all passed**, no console errors.
  The screenshots in [`../screenshots/`](../screenshots/) come from this run (the result page shows the
  ordinal score of decision #37). A second pass with one of the local phone photographs (21 checks, all
  passed) confirmed that a WhatsApp JPEG displays correctly; its screenshots were not kept in the repository.
- The stack was left running for the demonstration; the named volume was kept.

## Run 7: JPEG reliability condition, 07f55e3 (2026-12-06)

The Run 6 clone, fast-forwarded to 07f55e3 (decision #38) and rebuilt with the layer cache (22 s).

- `scripts/docker-smoke.sh`: **22 passed, 0 failed**.
- Through nginx: `01_clean.png` saved by Pillow as JPEG quality 75 returned `limited` with the condition
  `jpeg_quality_between_training_bands` (class ACCEPTABLE, compression detected); the same image at
  quality 30 returned `supported` with no condition and compression detected.
- Browser check: the first attempt got 26 of 27, then a second attempt could not load the first page: the
  WSL VM had stopped when its keep-alive process expired, and the stack was down (`/ready` gave no answer).
  After restarting the VM and `docker compose up -d --wait`, the check passed **27 of 27** with no console
  errors. The result page for the quality-75 JPEG showed the "Outside some training conditions" badge, the
  condition's message, and the compression card with its detection, an "Uncertain" badge and the note.
- Laptop on battery. The stack was left running; the named volume was kept.

## Run 8: interface polish, 14c6028 (2026-12-06)

The Run 6 clone, fast-forwarded to 92d0cb2 and then 14c6028 (frontend layout and wording, README and docs; no
backend, model or feature change) and rebuilt with the layer cache (19 s).

- `scripts/docker-smoke.sh`: **22 passed, 0 failed**, on both commits.
- Browser check against the long-running stack (port 8080), with `02_blur.png`, `08_compound.png` and a
  truncated PNG: **24 checks, all passed**, no console errors. Run 6 had 27 checks because it uploaded one more
  valid image; the checks themselves are unchanged.
- The history of that stack holds earlier test uploads, including local phone photographs, so the screenshots
  were taken on a second Compose project (`-p pixeliq-shots`, port 8081) with a new, empty volume: **24 of 24**
  again. The screenshots in [`../screenshots/`](../screenshots/) now come from this run and replace those of
  Run 6; they show only the sample images. The second project and its volume were then removed
  (`down -v`); the `pixeliq-data` volume was not touched.
- Laptop on battery. The main stack was left running.

## Run 9: limit messages and optional rate limiting, uncommitted working tree on 443637f (2026-12-07)

A fresh clone of 443637f in WSL with the working tree's changes copied in (frontend limit messages, optional
nginx rate limit, annotation tooling, experiments and documentation; no backend, model or feature change).
Separate Compose project (`pixeliq-e`, port 8081, images tagged `check-e`), new volume.

- `scripts/docker-smoke.sh`: **22 passed, 0 failed**.
- Rate limit **off** (default): 15 rapid `POST /api/v1/analyze` all returned 201.
- Rate limit **on** (`PIXELIQ_RATE_LIMIT=on`, 6 a minute, burst 2), frontend container recreated: 6 rapid
  analyses returned 201, 201, 201, 429, 429, 429; a batch request while limited returned 429 with
  `Content-Type: application/json`, `Retry-After: 60`, an `X-Request-ID` and the error envelope with code
  `RATE_LIMITED`; 8 history requests, `/ready` and the UI page returned 200; one analysis after 11 s returned
  201. The rendered configuration contained the `map`, `limit_req_zone` (6r/m) and two `limit_req` lines.
- A 32 × 32 PNG returned `422 IMAGE_TOO_SMALL` with `details.min_side = 64`, single and in a batch: the values
  the new frontend message shows.
- Browser check with the limit off (`01_clean.png`, `02_blur.png`, `05_noise.png`, a truncated PNG): **27 of
  27**, no console errors. A first attempt finished its checks but stopped before writing its summary, when
  Windows refused to delete the temporary browser profile; the second attempt completed.
- The project, its volume and its images were then removed; the main stack and `pixeliq-data` were not touched.

## Not verified

- Docker Desktop, macOS and native Linux hosts.
- Running behind a TLS-terminating proxy.
- GitHub Actions: `.github/workflows/ci.yml` runs the same smoke test, but it has not run, because the repository has no remote.
