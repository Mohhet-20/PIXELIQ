# PIXELIQ

Image quality assessment and defect detection with a locally run machine-learning model.

## Overview

PIXELIQ checks an uploaded photograph for six technical defects: blur, underexposure, overexposure, noise,
compression artefacts, and corruption. For each defect it reports a calibrated probability and a severity level.
It also gives an overall quality class (acceptable, degraded or defective) with a 0–100 score. Every result
shows the image measurements behind it and says how closely the image resembles the training data. Results are
stored and can be browsed later.

Everything runs locally. The model ships with the repository, and no external AI or vision service is called.

![Analysis result with the quality class, detected defects and image](docs/screenshots/run-10/desktop-result-summary.png)

## Key capabilities

- Single-image and batch analysis of JPEG, PNG, WebP and BMP files. Limits: up to 15 MiB and 50 megapixels per
  image, at least 64 px per side, and up to 10 files per batch.
- For each defect: a calibrated presence probability shown against its decision threshold, a severity level
  (none, mild, moderate or severe), the supporting measurements, and how the probability changes when they do.
- Presence and severity come from separate models. When they disagree, both results are shown; neither one
  overrides the other.
- Regional maps of sharpness, brightness, clipping and noise on a 4 × 4 grid, which mark tiles that look unusual
  compared with clean training images.
- A reliability status (`supported`, `limited` or `out_of_distribution`), which warns when the image falls
  outside the conditions the model was trained on.
- A history of past results, with filters and paging, stored in SQLite.
- A REST API with OpenAPI documentation and one error format for every endpoint.
- A responsive, keyboard-accessible interface that works from phone to desktop widths.

## How assessment works

```
upload → format and size checks → strict decode → canonical RGB image (long side ≤ 1024 px)
       → 60 measurements, whole-image and per tile
       → 6 presence heads (calibrated) + 6 severity heads + 1 quality classifier
       → agreement check, evidence, regional maps, reliability rule → stored result
```

1. **Measurements.** OpenCV and NumPy compute 60 named measurements of sharpness, exposure, contrast, noise,
   JPEG blockiness, corruption and colour, over the whole image and per tile.
2. **Defect presence.** One gradient-boosted classifier per defect. Its output is calibrated with isotonic
   regression and compared with a fixed threshold.
3. **Severity.** One classifier per defect predicts the level. These scores are not calibrated, and the
   interface says so.
4. **Overall quality.** A three-class classifier with calibrated probabilities. The score is
   100 × P(acceptable) + 50 × P(degraded), which is the expected class on a 0–100 scale, not a perceptual
   rating.
5. **Reliability.** The measurements are compared with their training ranges. An image with 10 or more values
   outside those ranges is marked `out_of_distribution`. Input conditions that training never covered, such as
   small images or unusual JPEG quality, are marked `limited`.

At start-up the service checks the model's SHA-256, its freeze record and the feature fingerprint. If any of
these checks fails, the service does not start.

## Technology stack

| Layer | Technology |
|---|---|
| Image analysis and model | Python 3.11, NumPy, OpenCV, Pillow, scikit-learn (HistGradientBoosting) |
| Backend | FastAPI, Pydantic, SQLAlchemy, SQLite |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS, TanStack Query |
| Deployment | Docker Compose, nginx; Render (API) and Vercel (UI) |

Exact versions are pinned in `ml/requirements.txt`, `backend/requirements.txt` and
`frontend/package-lock.json`.

## Architecture overview

```
ml/         feature extraction, dataset generation, training and evaluation; the release model
backend/    FastAPI service: validation, decoding, inference, storage, REST API
frontend/   React single-page application
docs/       design, model, evaluation and operations documentation
samples/    openly licensed example images with the model's output for each
```

In Docker, nginx serves the frontend and forwards `/api` to the backend container. The backend runs as a
non-root user on a read-only file system, and the SQLite database is kept on a named volume. Module boundaries,
security controls and design decisions are described in [docs/architecture.md](docs/architecture.md).

## Screenshots

| Regional map with an unusual tile | Batch analysis with a rejected file |
|---|---|
| ![Regional map](docs/screenshots/run-10/desktop-heatmap.png) | ![Batch page](docs/screenshots/run-10/desktop-batch.png) |
| **History with filters** | **Result on a phone (390 px)** |
| ![History](docs/screenshots/run-10/desktop-history.png) | ![Phone layout](docs/screenshots/run-10/phone-result-summary.png) |

The example images come from `samples/` ([attribution](samples/ATTRIBUTION.md)).

## Installation and setup

You need Python 3.11 and Node.js 24. The commands below are for Windows PowerShell; on Linux or macOS, use
`.venv/bin/python` instead.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r ml/requirements.txt -r backend/requirements.txt
cd frontend; npm ci; cd ..

# backend on http://127.0.0.1:8000
.venv\Scripts\python -m uvicorn pixeliq.main:create_app --factory --app-dir backend/src --host 127.0.0.1 --port 8000

# frontend on http://127.0.0.1:5173 (second terminal)
cd frontend; node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173
```

Open http://127.0.0.1:5173 and upload an image, or try the examples in [samples/](samples/). Configuration,
troubleshooting and the individual test commands are covered in [docs/development.md](docs/development.md).

To run all the checks (lint, type checks, backend and frontend tests, model integrity and the production
build), use Git Bash or Linux:

```bash
bash scripts/verify.sh
```

## Running with Docker

You need Docker Engine with the Compose plugin; on Windows, run it in WSL2.

```bash
docker compose up --build -d     # backend and frontend, with health checks
bash scripts/docker-smoke.sh     # optional end-to-end check
```

Open http://127.0.0.1:8080. History is kept in the `pixeliq-data` volume. Configuration, including optional
per-client rate limiting, is described in [docs/deployment.md](docs/deployment.md).

For a hosted deployment, `render.yaml` runs the API on Render with a persistent disk, and `frontend/vercel.json`
serves the UI on Vercel ([docs/deployment.md](docs/deployment.md) §8).

## API overview

When the backend runs locally, interactive documentation is available at http://127.0.0.1:8000/api/v1/docs.

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/analyze` | Analyse one image (multipart field `file`) |
| `POST /api/v1/analyze/batch` | Analyse several images (field `files`); one result or error per file |
| `GET /api/v1/analyses` | Stored results, with `limit`, `offset`, `sort` and the `quality_class`, `defect` and `reliability` filters |
| `GET /api/v1/analyses/{id}` | One stored result |
| `GET /api/v1/model` | Model version, checksum, thresholds and validation summary |
| `GET /health`, `GET /ready` | Liveness; readiness (model and database) |

```bash
curl -F "file=@samples/images/02_blur.png" http://127.0.0.1:8000/api/v1/analyze
curl "http://127.0.0.1:8000/api/v1/analyses?limit=5&quality_class=DEGRADED"
```

Every error returns `error.code`, `message`, `details` and `request_id`. All fields and error codes are listed
in [docs/api-contract.md](docs/api-contract.md).

## Model and evaluation

The model was trained on 603 openly licensed photographs from Wikimedia Commons. Each one was degraded in
software with known parameters, and the images were split by photographer so that no source appears in more
than one split. HistGradientBoosting was chosen over logistic regression and random forest on grouped
validation.

**Held-out synthetic test set.** 998 images from 91 source photographs that were not used for training or model
selection:

| Defect | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Blur | 0.952 | 0.922 | 0.937 | 0.995 |
| Underexposure | 0.979 | 0.984 | 0.981 | 1.000 |
| Overexposure | 0.950 | 0.962 | 0.956 | 0.997 |
| Noise | 0.953 | 0.914 | 0.933 | 0.994 |
| Compression | 0.984 | 0.992 | 0.988 | 0.999 |
| Corruption | 0.888 | 0.888 | 0.888 | 0.987 |

Calibration error (ECE) for the presence heads is between 0.005 and 0.015. The overall quality classifier
reaches 0.907 accuracy and 0.914 macro F1.

**Independent evaluation.** The frozen model was run once, without any tuning, on the LIVE Image Quality
Assessment Database (Release 2, University of Texas at Austin). That dataset has 808 images of 29 scenes that
PIXELIQ never saw, each with human quality ratings. For the distortions that match a PIXELIQ defect, F1 was
0.976 for white noise, 0.927 for Gaussian blur and 0.896 for JPEG, with precision of 0.97 to 1.00. The quality
score ranks JPEG and noise images in the same order as people do, but not blurred images. The dataset is not
redistributed here.

**Robustness.** Predictions were identical across repeated runs and thread counts. Mirroring and half turns
changed nothing. A quarter turn hides row-based corruption, and images smaller than the training size produce
more false positives.

Full results, methods and failure cases are in [docs/evaluation.md](docs/evaluation.md) and
[docs/model-card.md](docs/model-card.md).

## Known limitations

- **Not validated on real camera defects.** Both the test set and the LIVE evaluation use distortions made in
  software. A protocol and an annotation tool for real photographs are ready, but no human labels exist yet
  ([docs/real-world-evaluation.md](docs/real-world-evaluation.md)).
- **The score is not a perceptual rating.** It follows PIXELIQ's own labelling rule, which is why it ranks
  blurred images poorly against human judgement. JPEG 2000 artefacts are mostly not recognised.
- **Technical defects only.** PIXELIQ does not judge content or aesthetics, and it has no detector for
  scratches, dust or obstructions. Deliberate styles, such as shallow depth of field or film grain, can read as
  defects.
- **Training conditions.** The model was trained on 1024 px images. Smaller images, and JPEGs saved at quality
  46–87, are marked `limited`. Screenshots, scans and documents are outside the intended use.
- **Localisation is approximate.** The regional maps are measurements, not a trained localiser. Their flags
  catch only part of the local defects in synthetic tests.
- **Operations.** There is no authentication or TLS, and rate limiting is off by default. Deploy PIXELIQ only on
  trusted networks or behind an authenticating proxy.

## Licence

The original PIXELIQ source code and documentation are released under the [MIT licence](LICENSE). The licence
does not extend to the trained model in `ml/artifacts/`, the sample and example images, the training source
list, the LIVE evaluation data or the software dependencies; these keep their own terms, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Author

Developed and maintained by Balaka Mohhet.
