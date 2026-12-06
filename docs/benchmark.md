# PIXELIQ — Performance Benchmark

These are measurements from single runs on one development machine. They describe this setup, not a
guaranteed service level, and no performance target is claimed beyond what is listed here.

- **§0** is the final application (regional maps, sensitivity, batch, observability, inference thread limit).
- **§1–4** are the Phase 4 measurement, kept unchanged for comparison. That code had no regional maps or
  sensitivity table.

## 0. Final measurement (2026-12-06)

### 0.1 Runs and raw files

All runs used the method of §1 with `--images-dir samples/images`: the eight generated images plus the nine
licensed sample images. No test-split images were used.

| Run | Code | Power | Raw file | Use |
|---|---|---|---|---|
| A | `069bdc1`, inference threads 1 (default) | mains | [`benchmark-2026-12-06-final-windows-069bdc1.txt`](benchmarks/benchmark-2026-12-06-final-windows-069bdc1.txt), the script's printed output | main result |
| B | `069bdc1`, `PIXELIQ_INFERENCE_THREADS=0` (scikit-learn default, one OpenMP thread per logical CPU) | mains for the first 10 images, then battery | [`benchmark-2026-12-06-final-windows-threads0.json`](benchmarks/benchmark-2026-12-06-final-windows-threads0.json) | baseline; only its first 10 images are comparable |
| C | `18abd2b`, threads 1; the server code is the same as A | battery | [`benchmark-2026-12-06-final-windows-battery.json`](benchmarks/benchmark-2026-12-06-final-windows-battery.json) | per-request p95 and "inference + decision"; absolute times are about 2.7× slower |

The laptop was unplugged during run B and stayed on battery (Balanced power plan). In run C, every stage was
2.5–4× slower than in run A, including model loading and feature extraction, which the code changes do not
touch. Run A's JSON was overwritten by run C. Its complete printed output, which is the source of the numbers
below, is kept as the log file.

### 0.2 Inference thread limit (decision #36)

scikit-learn's gradient-boosting models start a team of OpenMP threads (22 on this machine) for every predict
call. One analysis predicts a single row through 13 models, plus a small batch for the sensitivity table.
Starting and synchronising the threads cost far more than the prediction.

`PIXELIQ_INFERENCE_THREADS=1`, the default since `069bdc1`, limits OpenMP around those calls. The outputs are
identical (`backend/tests/test_inference_threads.py` compares all nine sample images field by field).

| | Threads 0 (before) | Threads 1 (now) |
|---|---|---|
| In-process A/B, `02_blur.png`, 25 alternating runs each: inference median / p95 | 246 / 296 ms | 45 / 50 ms |
| Same A/B: sensitivity median | 58 ms | 11 ms |
| Same A/B: total processing median / p95 | 548 / 594 ms | 294 / 311 ms |
| HTTP, 1024×768 PNG (runs B and A): client median | 605 ms | 304 ms |
| HTTP, `01_clean.png` (runs B and A): client median | 566 ms | 294 ms |
| Concurrency, 1 / 2 / 4 / 8 clients (B is on battery from here) | 1.27 / 0.83 / 1.14 / 1.36 analyses/s | 3.33 / 4.59 / 4.60 / 4.62 analyses/s |

The A/B rows alternate the two settings request by request, so a change in machine state affects both
equally. Run B's concurrency rows are on battery and overstate the gap.

### 0.3 Final latency (run A, mains power, threads 1; medians of 20 requests, ms)

| Image | Measured at | Decode + resize | Features (incl. decode) | Inference | Sensitivity | Regional | Client median | Client p95 |
|---|---|---|---|---|---|---|---|---|
| generated 640×480 PNG | 640×480 | 4.7 | 80.1 | 41.4 | 10.8 | 7.7 | 162.5 | 203.8 |
| generated 1024×768 PNG | 1024×768 | 10.6 | 206.9 | 42.3 | 10.9 | 19.0 | 304.2 | 411.1 |
| generated 1024×768 JPEG | 1024×768 | 7.0 | 197.1 | 41.1 | 10.7 | 18.8 | 292.3 | 355.7 |
| generated 2048×1536 JPEG | 1024×768 | 27.3 | 279.1 | 41.7 | 10.8 | 19.2 | 380.2 | 451.6 |
| generated 4000×3000 PNG (13.5 MiB) | 1024×768 | 192.4 | 462.4 | 41.3 | 11.1 | 18.9 | 618.2 | 658.2 |
| **generated 4000×3000 JPEG (12 MP)** | 1024×768 | **130.9** | **399.6** | **41.7** | 10.5 | 18.7 | 510.3 | **554.2** |
| sample images 01–09 (range of 9) | 683–1024 px | 10.0–17.7 | 179.5–193.0 | 40.4–42.1 | 10.2–11.0 | 16.6–17.3 | 274.5–298.9 | 306.1–347.3 |

Concurrency (1024×768 PNG, default limits of 2 running and 4 waiting):

| Clients | Results | Analyses per second | Latency median / p95 |
|---|---|---|---|
| 1 | 6 × 201 | 3.33 | 295 / 322 ms |
| 2 | 12 × 201 | 4.59 | 435 / 451 ms |
| 4 | 24 × 201 | 4.60 | 842 / 873 ms |
| 8 | 36 × 201, 12 × 503 | 4.62 | 1 293 / 1 333 ms |

Start-up and memory:
- model release load median 616 ms;
- process launch to ready 3.69 s;
- 207 MiB after start-up, 241 MiB after the run, 438 MiB peak.

### 0.4 Phase 0 budget (12 MP JPEG, `docs/architecture.md` §9 as written in Phase 0)

| Stage | Budget | Measured (run A unless stated) | Verdict |
|---|---|---|---|
| Decode + resize | < 250 ms | 131 ms median | met at the median |
| Feature extraction at 1024 px | < 300 ms | 269 ms median (399.6 total − 130.9 decode) | met at the median |
| Inference + decision | < 50 ms | Windows (run A): inference 41.7 ms median, with a few ms of decision work on top (run C, on battery: 175 ms inference + decision against 171 ms inference). Docker on mains power (§0.5): **41.4 ms median, 43.9 ms p95** over 30 requests; two later 12 MP runs gave 41.5 ms p95 each (`docker-verification.md` Run 5) | met for the 12 MP JPEG in the Docker deployment, median and p95, in three runs on this machine on mains power; on battery (Run 6) the median was 45.6 ms but the p95 58.7 ms. The p95 for the small PNG sample exceeded 50 ms in two of four runs (62.1, 53.8 ms), so the tail is not robust |
| End-to-end p95 | < 1.5 s | 554 ms client p95 | met |

The sensitivity table (about 11 ms) and the regional maps (about 19 ms) are explanations added after Phase 0.
They are outside "inference + decision" and inside the end-to-end figure.

### 0.5 Docker (Linux container in WSL2, mains power)

`scripts/docker_latency.py` was run against the Compose stack built from a clean clone of `18abd2b`, with 30
requests per image (`docs/benchmarks/docker-verification.md` Run 4):

| Image | Decode + resize | Features (incl. decode) | Inference | Inference + decision | Server processing |
|---|---|---|---|---|---|
| `02_blur.png` | 16.6 ms median | 123.2 ms | 37.9 / 42.7 ms (median / p95) | 39.1 / 44.8 ms | 181 / 202 ms |
| 12 MP JPEG | 107.5 ms | 252.7 ms | 39.5 / 42.1 ms | **41.4 / 43.9 ms** | 316 / 328 ms |

Feature extraction is faster in the Linux container than on Windows (§0.3). Before the thread limit, the same
container spent 1.0–1.6 s per analysis (Run 3, seen in the history page).

### 0.6 What was not changed

Feature extraction is now the largest cost. Its code and the 60-feature schema are frozen since Phase 2
(fingerprint `4954989d…1119`), so it was not optimised. Reducing the number of models or trees would need
retraining, which is out of scope.

## 1. Method

`backend/scripts/benchmark.py` (run from the repository root):

```powershell
.venv\Scripts\python backend\scripts\benchmark.py --out docs\benchmarks\benchmark-<date>-<os>.json
# optional: --images-dir <folder> adds real images; --quick for a short smoke run
```

1. **Model load**: `load_release` (including the SHA-256 checks of the model file) and `load_reference`, five
   times in-process. The first load can be slower if the files are not in the OS cache.
2. **Start-up**: launches a real uvicorn server on a temporary SQLite database and measures the time from
   process launch until `GET /ready` answers 200. This includes Python start-up and imports.
3. **Latency**: for each image, 3 warm-up requests, then 20 timed `POST /api/v1/analyze` requests, one at a
   time, over HTTP on localhost. Client time is the full request; stage times come from each response's
   `timings_ms` (measured by the server). The temporary database receives every result, so persistence is
   included in the client time.
4. **Concurrency**: 1, 2, 4 and 8 client threads each send 6 requests of the 1024×768 PNG at the same time,
   with the default limits (2 analyses at once, 4 waiting).
5. **Memory**: working set of the server process (Windows) or VmRSS/VmHWM (Linux) after start-up and the
   peak after the whole run. The script reads the real server PID, because a Windows venv `python.exe` is a
   launcher process.

Images: deterministic generated "photo-like" images (smooth illumination, fine noise, hard-edged shapes;
seed 20261206) at four sizes, each as PNG and JPEG (quality 90); plus eight held-out **test-split** images from
the dataset (seven PNG variants of the labelled test set and one JPEG re-encode), which are not part of the
repository (`ml/datasets/` is git-ignored).

## 2. Environment

| | |
|---|---|
| CPU | Intel Core Ultra 9 185H (16 cores, 22 logical processors) |
| Memory | 32 GiB |
| OS | Windows 11 Home (10.0.26200), AC power, normal desktop load (editor and browser open) |
| Python / libraries | 3.11.9 · NumPy 2.4.6 · OpenCV 4.14.0 · Pillow 13.0.0 · scikit-learn 1.9.1 |
| Server | uvicorn 0.55.0, one worker process; `PIXELIQ_OPENCV_THREADS=1`; other settings default |
| Code | commit `fc48467` plus the uncommitted Phase 4 working tree |

## 3. Results

### 3.1 Start-up

| Measure | Result |
|---|---|
| Model release load (5 runs) | first 587 ms, median 581 ms (min 560, max 622) |
| Feature reference load | median 0.8 ms |
| Process launch → `/ready` = 200 | 3.14 s |
| Server memory after start-up | 207 MiB (peak 212 MiB) |

### 3.2 Latency per image (20 requests each, milliseconds, medians unless stated)

"Decode + resize" is the extractor's `preprocess` stage; "Features" is the complete extraction (`total`,
including decode); "Server" is `processing_time_ms`; "Client" includes HTTP, multipart parsing and the
database write.

| Image | Format | File | Measured at | Decode + resize | Features | Inference | Server | Client median | Client p95 |
|---|---|---|---|---|---|---|---|---|---|
| generated 640×480 | PNG | 0.36 MiB | 640×480 | 6 | 89 | 74 | 166 | 186 | 202 |
| generated 640×480 | JPEG | 0.08 MiB | 640×480 | 4 | 92 | 78 | 171 | 183 | 204 |
| generated 1024×768 | PNG | 0.93 MiB | 1024×768 | 15 | 212 | 79 | 295 | 315 | 329 |
| generated 1024×768 | JPEG | 0.19 MiB | 1024×768 | 10 | 213 | 82 | 296 | 309 | 325 |
| generated 2048×1536 | PNG | 3.58 MiB | 1024×768 | 55 | 305 | 85 | 394 | 431 | 451 |
| generated 2048×1536 | JPEG | 0.69 MiB | 1024×768 | 43 | 311 | 96 | 408 | 432 | 462 |
| generated 4000×3000 | PNG | 13.51 MiB | 1024×768 | 201 | 476 | 98 | 588 | 672 | 720 |
| generated 4000×3000 | JPEG | 2.51 MiB | 1024×768 | 153 | 428 | 99 | 531 | 557 | 592 |
| test split, clean | PNG | 1.68 MiB | 819×1024 | 32 | 261 | 111 | 383 | 411 | 448 |
| test split, clean re-encoded | JPEG | 0.30 MiB | 819×1024 | 12 | 261 | 107 | 364 | 383 | 411 |
| test split, blur | PNG | 1.12 MiB | 819×1024 | 30 | 259 | 106 | 369 | 392 | 423 |
| test split, underexposure | PNG | 1.36 MiB | 819×1024 | 31 | 276 | 95 | 369 | 393 | 412 |
| test split, overexposure | PNG | 1.41 MiB | 819×1024 | 30 | 275 | 94 | 372 | 400 | 415 |
| test split, noise | PNG | 1.44 MiB | 1024×683 | 20 | 240 | 100 | 342 | 371 | 394 |
| test split, compression | PNG | 1.14 MiB | 819×1024 | 28 | 260 | 107 | 370 | 395 | 422 |
| test split, corruption | PNG | 0.28 MiB | 683×1024 | 11 | 212 | 116 | 330 | 345 | 382 |

Observations:

- Feature extraction dominates. It grows with the measured size up to the 1024 px cap; above it only decoding
  and downscaling grow (a 12-megapixel image adds about 150–200 ms of decode and resize).
- Model inference takes about 75–115 ms for one image. Every request runs 13 HistGradientBoosting models: six
  presence pipelines with their post-hoc calibrators, six multiclass severity models (one tree per class and
  boosting round) and the quality classifier with its calibrator. Measured in-process on one feature row
  (20 repetitions): presence ≈ 20 ms, severity ≈ 47 ms, quality ≈ 9 ms, `predict` ≈ 79 ms in total. The first
  requests after start-up were slower (one end-to-end request measured 242 ms of inference), which is why the
  benchmark warms up first.
- **The Phase 0 latency target is missed.** Phase 0 set a budget of under 50 ms for inference and decision.
  Inference alone takes about 79 ms in-process and 75–115 ms per request, so the target is not met. Reducing
  the number of models or trees per request would need retraining, which was out of scope for Phase 4
  (`docs/architecture.md` §9).
- The largest 12-megapixel PNG (13.5 MiB) is close to the default 15 MiB upload limit.

### 3.3 Concurrent clients (1024×768 PNG, default limits: 2 running + 4 waiting)

| Clients | Requests | Results | Completed per second | Latency median | Latency p95 |
|---|---|---|---|---|---|
| 1 | 6 | 6 × 201 | 2.77 | 358 ms | 378 ms |
| 2 | 12 | 12 × 201 | 3.37 | 594 ms | 651 ms |
| 4 | 24 | 24 × 201 | 3.59 | 1 071 ms | 1 210 ms |
| 8 | 48 | 36 × 201, 12 × 503 `SERVICE_BUSY` | 3.50 | 1 652 ms | 1 896 ms |

- Throughput rises only from 2.8 to 3.6 analyses per second. The analysis is CPU-bound Python, image decoding
  is serialised by a process-wide lock in the decoder (Pillow's pixel limit and truncation flag are
  process-global settings, so strict decodes must not overlap), and OpenCV is limited to one thread per
  analysis. More concurrency mostly adds waiting time.
- With 8 clients, requests beyond 2 running + 4 waiting were refused immediately with 503 and `Retry-After`,
  as designed, instead of queuing without bound.

### 3.4 Memory

| Point | Working set |
|---|---|
| After start-up | 207 MiB |
| After the run (current) | 262 MiB |
| Peak during the run | 449 MiB |

The peak includes the 4000×3000 images (a 12-megapixel RGB image is 36 MiB before conversion and
downscaling) and two concurrent analyses. With the defaults, at most 2 analyses run at once; raising
`PIXELIQ_MAX_CONCURRENT_ANALYSES` or `PIXELIQ_MAX_IMAGE_PIXELS` raises the peak.

## 4. Limitations of these measurements

- One machine, one run, a desktop with other applications open; no CPU pinning or frequency control. Expect
  variation of tens of percent between runs and machines.
- Client and server ran on the same machine, so the client competes for CPU in the concurrency test.
- Latencies were measured on localhost; network transfer of large uploads is not included.
- Memory is the process working set, not a breakdown per request.
- Start-up time includes Python import time and depends on disk caching.
- Only one uvicorn worker process was measured. Several workers would each load the model (about 200 MiB each).
- The generated images are synthetic and do not cover every real-world content type.
