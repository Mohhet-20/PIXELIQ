# PIXELIQ — API Contract (v1)

Status: implemented · Last updated: 2026-12-06

This document describes the API as implemented in `backend/src/pixeliq`. The machine-readable contract is the
OpenAPI document served at `/api/v1/openapi.json` (interactive docs at `/api/v1/docs`). A snapshot of it is kept
in `frontend/src/api/openapi.json`, and a backend test fails when the snapshot is out of date. The examples below
are trimmed copies of real responses from the frozen model.

Conventions:

- JSON, UTF-8. Times are ISO 8601 in UTC (`2026-12-06T04:43:39.319615Z`). Ids are UUID4.
- Every response carries an `X-Request-ID` header. A client may send its own (`[A-Za-z0-9._-]{1,64}`);
  anything else is replaced by a generated id. Errors repeat it as `error.request_id`.
- No authentication. CORS allows only the origins in `PIXELIQ_CORS_ORIGINS` (methods GET and POST).

---

## 1. Endpoints

| Method | Path | Purpose | Success |
|---|---|---|---|
| GET | `/health` | Liveness: the process answers | 200 |
| GET | `/ready` | Readiness: model loaded and database reachable | 200, or 503 |
| POST | `/api/v1/analyze` | Analyse one image and store the result | 201 + `Location` |
| POST | `/api/v1/analyze/batch` | Analyse several images; each file succeeds or fails on its own (§3.4) | 200 |
| GET | `/api/v1/analyses` | Stored results, paginated and filterable | 200 |
| GET | `/api/v1/analyses/{analysis_id}` | One stored result, in full | 200 |
| GET | `/api/v1/model` | The deployed model release (model card) | 200 |
| GET | `/metrics` | Internal counters and latency percentiles since start-up (not forwarded by nginx; 404 when `PIXELIQ_METRICS_ENABLED=false`; §2) | 200 |
| GET | `/api/v1/openapi.json`, `/api/v1/docs` | OpenAPI document and Swagger UI (404 when `PIXELIQ_API_DOCS_ENABLED=false`) | 200 |

`/health` and `/ready` sit at the root, not under `/api/v1`, so that process supervisors can probe them
without knowing the API version (decision #20).

---

## 2. `GET /health` and `GET /ready`

```json
GET /health  →  200
{"status": "ok", "version": "0.1.0"}

GET /ready   →  200 (or 503 with "status": "not_ready" and the failing check marked)
{"status": "ready", "version": "0.1.0",
 "checks": {"model": "ok", "database": "ok"},
 "model_version": "pixeliq-hist_gradient_boosting-20261205-1201ad5d",
 "feature_fingerprint": "4954989d7cd119f98bcc97225db1578d7b57703289958afe0629d945cbcf1119"}
```

The server does not start at all if the model release or feature reference fails verification (§9), so a
running server with `checks.model = "unavailable"` does not occur in normal operation.

`GET /metrics` returns counters of this process since it started (they reset on restart and cover one worker):

```json
{"uptime_seconds": 412.3, "requests_total": 57,
 "routes": {"/api/v1/analyze": {"requests": 9, "by_status_class": {"2xx": 7, "4xx": 2},
                                "latency_ms": {"window": 9, "p50": 640.2, "p95": 1210.8, "max": 1302.5}}, ...},
 "analyses": {"completed": 7, "failed": 2, "failed_by_code": {"UNSUPPORTED_MEDIA_TYPE": 2}},
 "batches": {"requests": 1, "files": 3},
 "version": "0.1.0", "model_version": "pixeliq-hist_gradient_boosting-20261205-1201ad5d",
 "gate": {"max_concurrent": 2, "max_waiting": 4, "admitted": 0}}
```

Route labels are bounded (ids become `{id}`, unknown paths `other`); latency percentiles cover the last 1000
requests of each route. Batch files are counted as analyses. The values above are illustrative. The Docker
nginx front end does not forward `/metrics`; read it inside the backend container (`docs/deployment.md` §6).
Every response also carries an `X-Request-ID` header (the client's, if it sent a valid one), which appears in
the access log line for that request.

---

## 3. `POST /api/v1/analyze`

Request: `multipart/form-data` with one file in the field `file`.

```bash
curl -F "file=@photo.jpg" http://127.0.0.1:8000/api/v1/analyze
```

- Accepted formats, identified from the file contents (magic bytes and the decoder), never from the file name
  or `Content-Type`: JPEG, PNG, WebP, BMP (configurable subset).
- Limits (defaults; all configurable, see `docs/development.md` §3): 15 MiB per upload, 50 megapixels,
  shortest side ≥ 64 px, aspect ratio ≤ 20. Truncated or malformed files are rejected; nothing is guessed.
- The image is measured at its own size when its long side is ≤ 1024 px, otherwise downscaled to a 1024 px
  long side (`image.analysis_scale`). EXIF orientation is applied. Transparency is composited over white.
- On success: `201 Created`, `Location: /api/v1/analyses/{id}`, and the stored result. The upload itself is
  not kept; only the result is stored.

### 3.1 Response (trimmed: the real response has six defects, 60 features and regional maps; numbers rounded to four decimals)

Recorded on 2026-12-06 from `samples/images/02_blur.png` with the frozen model, after three warm-up requests.

```json
{
  "id": "f72c96ea-b053-4f64-b5df-d2b349a650ba",
  "created_at": "2026-12-06T13:07:05.779954Z",
  "status": "completed",
  "image": {
    "filename": "02_blur.png",
    "format": "PNG",
    "file_size_bytes": 728684,
    "sha256": "9ca175753659444f0d39d8c9b9628da02614f5bc9923fdfc1b88ba27f60b650f",
    "width": 1024,
    "height": 708,
    "stored_width": 1024,
    "stored_height": 708,
    "exif_orientation": 1,
    "analysis_width": 1024,
    "analysis_height": 708,
    "analysis_scale": 1.0,
    "has_alpha": false,
    "alpha_transparent_fraction": 0.0,
    "grayscale_content": false,
    "n_frames": 1
  },
  "quality": {
    "source": "ml_model",
    "predicted_class": "DEGRADED",
    "probabilities": {"ACCEPTABLE": 0.0022, "DEGRADED": 0.8946, "DEFECTIVE": 0.1031},
    "calibrated": true,
    "calibration_method": "sigmoid",
    "score": 44.9554,
    "score_definition": "100 x P(ACCEPTABLE) + 50 x P(DEGRADED) from the calibrated quality classifier: the expected quality class on a 0-100 scale (ACCEPTABLE 100, DEGRADED 50, DEFECTIVE 0). The weight 50 is a chosen equal spacing of the ordered classes, not a measured value. A model output calibrated on synthetic validation data; not a human perceptual quality rating."
  },
  "defects": [
    {
      "type": "blur",
      "presence": {
        "source": "ml_model",
        "probability": 1.0,
        "threshold": 0.4911,
        "detected": true,
        "calibrated": true,
        "calibration_method": "isotonic"
      },
      "severity": {
        "source": "ml_model",
        "level": 1,
        "label": "mild",
        "probabilities": {"none": 0.0, "mild": 0.8352, "moderate": 0.1628, "severe": 0.002},
        "calibrated": false
      },
      "agreement": {
        "status": "consistent_present",
        "consistent": true,
        "message": "The presence model and the severity model both indicate this defect."
      },
      "evidence": [
        {
          "source": "measurement",
          "feature": "sharp_gradient_p99",
          "family": "sharpness",
          "unit": "luma/px",
          "description": "99th percentile of Sobel gradient magnitude.",
          "value": 21.5136,
          "global_importance": 0.0276,
          "train_without_defect": {"n": 3499, "p05": 21.8888, "p50": 52.6187, "p95": 79.7214},
          "train_with_defect": {"n": 1129, "p05": 5.0, "p50": 18.4159, "p95": 54.0335}
        }
      ],
      "sensitivity": {
        "source": "ml_model",
        "method": "Each evidence measurement is replaced, one at a time and then all together, by its median in training images without this defect; the presence model is run again with every other measurement unchanged.",
        "note": "Shows how the model's output responds to these measurements for this image. It is not a cause in the image: measurements are correlated, and a modified set of measurements may not correspond to any real image.",
        "single": [
          {
            "features": ["sharp_gradient_p99"],
            "values": [21.5136],
            "reference_values": [52.6187],
            "probability": 0.9902,
            "change": -0.0098,
            "detected": true
          }
        ],
        "combined": {
          "features": ["sharp_gradient_p99", "sharp_tile_max", "sharp_multiscale_ratio", "noise_impulse_fraction"],
          "values": [21.5136, 35.8286, 0.1769, 0.0],
          "reference_values": [52.6187, 4624.38, 1.1763, 0.0001],
          "probability": 0.3077,
          "change": -0.6923,
          "detected": false
        },
        "changes": null
      },
      "limitations": [
        "Sharpness is measured globally: shallow depth of field, smooth subjects or deliberately soft images can read as blur.",
        "On the synthetic test split, motion blur was detected less often (recall 0.86) than Gaussian or defocus blur (1.00).",
        "Blur severity is weak: moderate blur was recognised as moderate in 36 % of test cases."
      ]
    }
  ],
  "summary": {"detected_defects": ["blur"], "disagreements": []},
  "features": [
    {
      "source": "measurement",
      "name": "sharp_laplacian_var",
      "family": "sharpness",
      "unit": "luma^2",
      "value": 12.4851,
      "training_low": 0.5954,
      "training_high": 28584.1,
      "outside_training_range": false
    }
  ],
  "reliability": {
    "source": "reference",
    "status": "supported",
    "features_outside_training_range": [],
    "out_of_distribution_threshold": 10,
    "validation_flag_rate": 0.0081,
    "conditions": [],
    "notes": [
      "The models were trained and evaluated on synthetic degradations of curated photographs. Accuracy on real-world images has not been established.",
      "Presence and quality probabilities were calibrated on synthetic validation data. Severity scores are not calibrated: read them as a ranking of levels, not as probabilities.",
      "Presence and severity come from separate models and can disagree. Both are shown unchanged.",
      "The out-of-distribution status is a rule on training feature ranges, not a probability. It does not catch unfamiliar degradations: haze, colour casts, vignetting, gamma changes and WebP compression applied to validation images were all reported as supported (ml/reports/stress_test.md)."
    ]
  },
  "model": {
    "version": "pixeliq-hist_gradient_boosting-20261205-1201ad5d",
    "model_sha256": "275dd294ccaf23cea633be7f288ea33a22b64f4a2c62b213981de835942030bb",
    "feature_schema_version": "1.0.0",
    "feature_fingerprint": "4954989d7cd119f98bcc97225db1578d7b57703289958afe0629d945cbcf1119",
    "presence_model": "hist_gradient_boosting (calibration: isotonic)",
    "severity_model": "hist_gradient_boosting multiclass (uncalibrated)",
    "quality_model": "hist_gradient_boosting (calibration: sigmoid)"
  },
  "processing_time_ms": 241.49,
  "timings_ms": {
    "preprocess": 14.523,
    "sharpness": 55.478,
    "exposure": 30.067,
    "contrast": 13.9,
    "noise": 39.895,
    "compression": 6.09,
    "corruption": 9.291,
    "color": 8.158,
    "total": 179.625,
    "inference": 34.931,
    "sensitivity": 9.178,
    "regional": 16.255
  }
}
```

### 3.2 What each part means

| Field | Source | Meaning |
|---|---|---|
| `quality` | ML: quality classifier | Overall class ACCEPTABLE / DEGRADED / DEFECTIVE with calibrated probabilities. A separate model, **not** computed from the defect results. |
| `quality.score` | ML, derived | The overall quality score (0–100): `100 × probabilities.ACCEPTABLE + 50 × probabilities.DEGRADED`, the expected quality class with ACCEPTABLE 100, DEGRADED 50, DEFECTIVE 0 (decision #37). The weight 50 is a chosen equal spacing of the ordered classes, not a measured value. It uses no defect results. It is a calibrated model output (on synthetic validation data), **not** a human perceptual rating. Results stored with the earlier definition (`100 × P(ACCEPTABLE)`, decision #30) are re-scored when read; a stored value that matches neither definition is rejected. Ordering on validation: `ml/reports/quality_score.md`. |
| `defects[].presence` | ML: one presence head per defect | Calibrated probability that the defect is present; `detected` is `probability ≥ threshold` with the frozen per-defect threshold. |
| `defects[].severity` | ML: one severity head per defect | Level 0–3 (`none`, `mild`, `moderate`, `severe`) = the highest score. The scores are **not calibrated** (`calibrated: false`): read them as a ranking of levels, not as probabilities. |
| `defects[].agreement` | Rule on the two outputs above | `consistent_present` (detected and level ≥ 1), `consistent_absent` (not detected and level 0), `presence_without_severity` (detected, level 0), `severity_without_presence` (not detected, level ≥ 1). Neither output is changed to make them agree. |
| `summary` | Derived | `detected_defects`: defects whose presence head fired. `disagreements`: defects whose agreement is not consistent. |
| `defects[].evidence` | Measurements | The defect head's most important features (global validation permutation importance, at most four), the image's value, and the training distribution without and with the defect (5th/50th/95th percentiles). Global importance, **not** a per-image attribution. |
| `defects[].sensitivity` | ML: the frozen presence head re-run | Each evidence feature replaced, one at a time and then together, by its median in training images without the defect; the resulting calibrated `probability`, its `change` and whether it would be `detected`. The model's response for this image, **not** a causal explanation (`docs/explanations.md` §2). `null` in older results. |
| `defects[].limitations` | Fixed text | Known weaknesses of that head, with figures from the evaluation reports. |
| `features` | Measurements | All 60 features with their training 0.5–99.5 % range. Deterministic; no confidence applies. |
| `reliability` | Rule against the training data | See §3.3. |
| `regions` | Measurements + thresholds from clean training images | Per-tile maps (4 × 4 grid: `sharpness`, `brightness`, `highlight_clip`, `shadow_clip`, `noise`), tile bounds, the six "unusual region" rules with their thresholds and flag rates, and `flags` (tiles strictly beyond a threshold). Not model outputs, not detections, not inputs to the model (decision #32, `docs/regional-maps.md`). `null` in results stored before it existed, or if the maps could not be computed. |
| `timings_ms` | Server | Feature-family timings, `total` extraction time, model `inference` time and `regional` (maps) time; `processing_time_ms` is the whole analysis. |

### 3.3 Reliability (out-of-distribution rule)

`reliability.status` is one of:

| Status | Rule | What it means |
|---|---|---|
| `supported` | Fewer than `out_of_distribution_threshold` (k = 10) features outside their training 0.5–99.5 % range, and no warning condition | The measurements look like the training data. This does not guarantee a correct result. |
| `limited` | A warning condition, fewer than k features outside | A valid image outside some training conditions: `below_training_resolution` (long side < 1024 px), `aspect_ratio_outside_training` (> 2.107), `grayscale_image`, `transparency`, `multiple_frames`, `jpeg_quality_between_training_bands` (a JPEG whose quantisation tables correspond to quality 46–87, which training never contained; the compression result also carries a note). Results are shown but are less certain. |
| `out_of_distribution` | k or more features outside the training range | The image is unlike the training data; treat the predictions as unreliable. |

Info conditions (`downscaled_for_analysis`, `webp_compression`) do not change the status. k is the smallest
value whose flag rate on the validation split is ≤ 1 % (observed 0.81 %). The status is a rule, not a
probability. It does not catch unfamiliar degradation types: in the stress test, haze, colour casts,
vignetting, gamma changes and WebP compression were all reported `supported` (`docs/calibration-and-reliability.md`).

Unsupported input is different from out-of-distribution input: a file the service cannot analyse is rejected
with an error (§7) and produces no result.

### 3.4 `POST /api/v1/analyze/batch`

Multipart field `files`, repeated (at most `PIXELIQ_MAX_BATCH_FILES`, default 10; the whole body at most
`PIXELIQ_MAX_BATCH_BYTES`, default 50 MiB, plus the 64 KiB multipart allowance). Each file must also be within
`PIXELIQ_MAX_UPLOAD_BYTES`.

```bash
curl -F "files=@a.png" -F "files=@b.jpg" -F "files=@notes.txt" http://127.0.0.1:8000/api/v1/analyze/batch
```

```json
{"total": 3, "completed": 2, "failed": 1,
 "items": [
   {"index": 0, "filename": "a.png", "status": "completed", "result": {"id": "…", "…": "same as POST /analyze"}, "error": null},
   {"index": 1, "filename": "b.jpg", "status": "completed", "result": {"…": "…"}, "error": null},
   {"index": 2, "filename": "notes.txt", "status": "failed", "result": null,
    "error": {"code": "UNSUPPORTED_MEDIA_TYPE", "message": "The file is not a supported image. …", "details": {"allowed_formats": ["JPEG", "PNG", "WEBP", "BMP"]}}}
 ]}
```

- Files are analysed **one after another**, in upload order, by the same code as `POST /analyze`. Each file
  takes one slot of the admission gate (§7 `SERVICE_BUSY`), so a batch never holds more than one slot and the
  concurrency limits apply unchanged. A file that waits too long fails with `SERVICE_BUSY`; the batch goes on.
- Each completed file is stored in its own transaction and appears in the history like a single upload. A
  file whose storage fails reports `DATABASE_UNAVAILABLE`; the others are unaffected.
- Item errors use the codes of §7. Unexpected failures report `INTERNAL_ERROR`; their details go to the log.
- Request-level errors: `400 MISSING_FILE` (no `files`), `400 TOO_MANY_FILES` (`details`:
  `max_batch_files`, `received`), `413 FILE_TOO_LARGE` for the whole body (`details`: `max_batch_bytes`).
- The response is 200 even when every file failed: read `completed` and `failed`.

---

## 4. `GET /api/v1/analyses`

Query parameters (all optional):

| Parameter | Values | Default |
|---|---|---|
| `limit` | 1–100 | 20 |
| `offset` | 0–1 000 000 | 0 |
| `sort` | `-created_at` (newest first) or `created_at` | `-created_at` |
| `quality_class` | `ACCEPTABLE`, `DEGRADED`, `DEFECTIVE` | — |
| `defect` | a defect type: results where its presence head fired | — |
| `reliability` | `supported`, `limited`, `out_of_distribution` | — |

Ordering is by `(created_at, id)`, so pages are stable even when timestamps are equal. Invalid values give
`422 VALIDATION_ERROR`.

```json
{
  "items": [
    {
      "id": "997ea8ed-b0be-463d-8d81-a833b6cd32ac", "created_at": "2026-12-06T13:06:08.295146Z",
      "filename": "small.png", "image_format": "PNG", "width": 320, "height": 240,
      "quality_class": "DEFECTIVE", "quality_probability": 0.5002, "quality_score": 35.171,
      "detected_defects": [],
      "disagreement_count": 0, "reliability_status": "limited",
      "model_version": "pixeliq-hist_gradient_boosting-20261205-1201ad5d", "processing_time_ms": 63.879
    }
  ],
  "total": 4, "limit": 20, "offset": 0
}
```

## 5. `GET /api/v1/analyses/{analysis_id}`

Returns the stored result exactly as `POST /analyze` returned it. An unknown id gives `404 NOT_FOUND`; a
value that is not a UUID gives `422 VALIDATION_ERROR`.

## 6. `GET /api/v1/model`

The deployed release, read from its metadata and feature reference: version, creation time, model SHA-256,
feature schema and fingerprint; presence family, calibration and frozen thresholds; severity approach
(`calibrated: false`); quality classifier; the validation summary (labelled optimistic, because validation
took part in model selection); the reliability rule and its k; the training conditions; and general
limitation notes.

---

## 7. Errors

Every error has the same envelope and never contains stack traces or server paths:

```json
{"error": {"code": "IMAGE_DECODE_FAILED",
           "message": "The image could not be decoded. The file may be truncated or malformed.",
           "details": {}, "request_id": "15633cd3-e01a-45de-9307-76f92e39c4b2"}}
```

| HTTP | `code` | When | `details` |
|---|---|---|---|
| 400 | `MISSING_FILE` | No multipart field `file` (or not multipart) | — |
| 400 | `EMPTY_FILE` | Zero-byte upload | — |
| 400 | `TOO_MANY_FILES` | Batch with more than `PIXELIQ_MAX_BATCH_FILES` files | `max_batch_files`, `received` |
| 404 | `NOT_FOUND` | Unknown analysis id (a well-formed UUID) or unknown path | — |
| 405 | `METHOD_NOT_ALLOWED` | Wrong method, e.g. `PUT /api/v1/model` | — |
| 413 | `FILE_TOO_LARGE` | Upload over the byte limit (refused while streaming); for a batch, the whole body over the batch limit | `max_upload_bytes` or `max_batch_bytes` |
| 415 | `UNSUPPORTED_MEDIA_TYPE` | Not a JPEG/PNG/WebP/BMP by content, or a format not allowed | `allowed_formats` |
| 422 | `IMAGE_DECODE_FAILED` | Truncated or malformed image data | — |
| 422 | `IMAGE_TOO_SMALL` | Shortest side below the minimum | `min_side` |
| 422 | `IMAGE_TOO_LARGE_PIXELS` | More pixels than allowed (checked from the header) | `max_pixels` |
| 422 | `UNSUPPORTED_DIMENSIONS` | Aspect ratio above the limit | `max_aspect_ratio` |
| 422 | `IMAGE_NOT_MEASURABLE` | A feature could not be computed or was not finite | — |
| 422 | `VALIDATION_ERROR` | Invalid query or path parameters, including an analysis id that is not a UUID | `problems` |
| 429 | `RATE_LIMITED` | Too many analysis requests (nginx's optional limit, or the backend's `PIXELIQ_RATE_LIMIT_*`); `Retry-After` | — |
| 500 | `INFERENCE_FAILED` | The model raised an error or returned non-finite values (nothing stored) | — |
| 500 | `INTERNAL_ERROR` | Unexpected failure (logged with the request id) | — |
| 503 | `SERVICE_BUSY` | All analysis slots and waiting places taken, or the wait timed out; `Retry-After: 5` | limits |
| 503 | `DATABASE_UNAVAILABLE` | The result could not be stored (the transaction is rolled back; nothing is kept) | — |
| 503 | `MODEL_UNAVAILABLE` | No model loaded | — |

The frontend adds two client-side codes for failures that never reach the API: `NETWORK_ERROR` (no response)
and `HTTP_ERROR` (a response without the envelope, e.g. from a proxy).
