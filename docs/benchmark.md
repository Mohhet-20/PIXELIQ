# PIXELIQ — Performance Benchmark

Status: measured 2026-12-06 on one development machine · raw results:
[`docs/benchmarks/benchmark-2026-12-06-windows.json`](benchmarks/benchmark-2026-12-06-windows.json)

These are measurements from a single run on a single machine. They describe this setup, not a guaranteed
service level, and no performance target is claimed beyond what is listed here.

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
