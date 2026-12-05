# PIXELIQ — API Contract (v1)

Status: Phase 0 design · Implemented in Phase 4

Base path: `/api/v1`. JSON uses `snake_case`. Timestamps are ISO 8601 UTC. IDs are UUID4 strings.
The FastAPI OpenAPI schema (`/api/v1/openapi.json`, docs at `/api/v1/docs`) is the machine-readable
contract; this document is the design intent and must stay consistent with it.

Endpoints are added only when their underlying functionality works end-to-end. Until the model bundle exists,
`POST /analyze` is not registered (rather than returning placeholder output).

---

## 1. Endpoints

| Method | Path | Purpose | Success |
|---|---|---|---|
| GET | `/api/v1/health` | Liveness + readiness (DB reachable, model loaded) | 200 / 503 |
| POST | `/api/v1/analyze` | Analyse one uploaded image | 201 |
| GET | `/api/v1/analyses` | Paginated analysis history | 200 |
| GET | `/api/v1/analyses/{analysis_id}` | Full stored analysis | 200 |
| GET | `/api/v1/analyses/{analysis_id}/preview` | Re-encoded preview image (if stored) | 200 `image/webp` |
| GET | `/api/v1/model` | Deployed model metadata and evaluation summary | 200 |

Planned after the core workflow: `POST /api/v1/analyze/batch`, `DELETE /api/v1/analyses/{id}`.

---

## 2. `GET /api/v1/health`

```json
{
  "status": "ok",                 // "ok" | "degraded"
  "version": "0.1.0",
  "database": "ok",               // "ok" | "unavailable"
  "model_loaded": true,
  "model_version": "pixeliq-xgboost-20261206-ab12cd3"
}
```
Returns **503** with the same body (`status: "degraded"`) if the database or model is unavailable.

---

## 3. `POST /api/v1/analyze`

Request: `multipart/form-data`, field `file` (required). Optional query `store_preview` (bool, default from config).

Response **201**, `Location: /api/v1/analyses/{id}`. Shape below; values are **illustrative placeholders that
show types, not real model output**.

```json
{
  "id": "uuid",
  "created_at": "2026-12-06T10:15:30Z",
  "status": "completed",
  "image": {
    "filename": "string (sanitized display name)",
    "format": "JPEG",
    "width": 4032, "height": 3024,
    "analysis_width": 1024, "analysis_height": 768,
    "file_size_bytes": 0,
    "sha256": "hex"
  },
  "quality": {
    "score": 0.0,                    // 0–100, one decimal
    "label": "Excellent | Good | Fair | Poor | Unusable",
    "scoring_version": "1"
  },
  "defects": [                       // always all six ML heads, detected or not
    {
      "type": "blur",                // blur | underexposure | overexposure | noise | compression | corruption
      "source": "ml_model",
      "detected": true,
      "severity": "moderate",        // none | mild | moderate | severe
      "severity_index": 0.0,         // expected normalized severity 0–1
      "confidence": 0.0,             // calibrated probability of the reported outcome
      "uncertain": false,
      "probabilities": { "none": 0.0, "mild": 0.0, "moderate": 0.0, "severe": 0.0 },
      "evidence": [
        { "feature": "laplacian_variance", "label": "Laplacian variance",
          "value": 0.0, "reference_range": [0.0, 0.0], "deviation": "below" }
      ],
      "top_contributions": [         // null when the model type has no per-prediction attribution
        { "feature": "laplacian_variance", "contribution": 0.0 }
      ],
      "explanation": "string"
    }
  ],
  "potential_defects": [             // rule-based; never carry confidence
    {
      "type": "localized_highlight_clipping",   // | localized_shadow_clipping | possible_localized_blur | color_cast | low_contrast
      "source": "rule",
      "severity": "mild",
      "confidence": null,
      "regions": [ { "row": 0, "col": 2, "value": 0.0 } ],   // 4×4 grid cells
      "explanation": "string"
    }
  ],
  "integrity": {
    "source": "integrity",
    "decodable": true,
    "truncated": false,
    "decoded_fraction": 1.0,
    "notes": []
  },
  "statistics": {                    // source: measurement — grouped for display
    "sharpness":  { "laplacian_variance": 0.0, "tenengrad_mean": 0.0, "edge_density": 0.0 },
    "exposure":   { "mean_luminance": 0.0, "p1": 0.0, "p99": 0.0,
                    "underexposed_ratio": 0.0, "overexposed_ratio": 0.0 },
    "contrast":   { "rms_contrast": 0.0, "dynamic_range": 0.0 },
    "noise":      { "noise_sigma_estimate": 0.0 },
    "compression":{ "blockiness": 0.0 },
    "color":      { "saturation_mean": 0.0, "colorfulness": 0.0 },
    "histogram":  { "luminance": [0, 0, "… 32 bins"], "entropy": 0.0 },
    "regional":   { "brightness_grid": [[0.0]], "sharpness_grid": [[0.0]] }
  },
  "explanation": {
    "summary": "string",
    "key_factors": ["string"]
  },
  "reliability": {
    "in_distribution": true,
    "out_of_range_features": [],
    "notes": []
  },
  "model": {
    "version": "string",
    "algorithm": "string",
    "feature_schema_version": "string"
  },
  "processing_time_ms": 0,
  "preview_url": "/api/v1/analyses/{id}/preview"
}
```

Rule: a top-level `issues` view is not duplicated in the payload; the UI derives "detected issues" as
`defects[detected=true] ∪ potential_defects ∪ integrity problems`, ordered by severity.

---

## 4. `GET /api/v1/analyses`

Query parameters:

| Param | Type | Default | Constraints |
|---|---|---|---|
| `limit` | int | 20 | 1–100 |
| `offset` | int | 0 | ≥ 0 |
| `label` | string | — | one of the quality labels |
| `defect` | string | — | defect type; returns analyses where it was detected |
| `sort` | string | `-created_at` | `created_at`, `-created_at`, `score`, `-score` |

```json
{
  "items": [
    {
      "id": "uuid", "created_at": "…", "filename": "…",
      "quality_score": 0.0, "quality_label": "Fair",
      "detected_defects": ["blur", "noise"],
      "model_version": "…",
      "preview_url": "…|null"
    }
  ],
  "total": 0, "limit": 20, "offset": 0
}
```

## 5. `GET /api/v1/analyses/{analysis_id}`

Returns the stored analysis in exactly the `POST /analyze` response shape (the response is persisted verbatim
alongside indexed summary columns). 404 if not found; 422 if the id is not a valid UUID.

## 6. `GET /api/v1/model`

Model metadata from the bundle: version, algorithm, feature list, label schema, calibration method, validation
and test metrics summary, training dataset summary. Lets the UI show a model card without hard-coded numbers.

---

## 7. Errors

All errors share one envelope:

```json
{
  "error": {
    "code": "UNSUPPORTED_MEDIA_TYPE",
    "message": "Human-readable, safe to display.",
    "details": { },
    "request_id": "uuid"
  }
}
```

| HTTP | `code` | When |
|---|---|---|
| 400 | `MISSING_FILE` | no `file` part / empty upload |
| 404 | `NOT_FOUND` | unknown analysis id / no preview |
| 413 | `FILE_TOO_LARGE` | exceeds `PIXELIQ_MAX_UPLOAD_BYTES` (detected while streaming) |
| 415 | `UNSUPPORTED_MEDIA_TYPE` | magic bytes not an allowed format (extension ignored) |
| 422 | `IMAGE_DECODE_FAILED` | allowed format but undecodable |
| 422 | `IMAGE_TOO_SMALL` / `IMAGE_TOO_LARGE_PIXELS` | dimension / decompression-bomb limits |
| 422 | `VALIDATION_ERROR` | invalid query/path parameters (FastAPI validation, re-enveloped) |
| 500 | `INTERNAL_ERROR` | unexpected; details only in logs |
| 503 | `MODEL_UNAVAILABLE` / `DATABASE_UNAVAILABLE` | dependency not ready |

A request id (`X-Request-ID`, generated if absent) is returned on every response and logged.

Note on partially decodable files: a truncated but partially decodable image is **analysed** (201) and reported
through `integrity.truncated = true` and the `corruption` head, because a quality inspection tool should report
that defect rather than reject the file.
