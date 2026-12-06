"""Export the API contract and real example responses for the frontend.

    .venv/Scripts/python backend/scripts/export_frontend_contract.py

Writes, under ``frontend/src/api/``:

* ``openapi.json``: the OpenAPI document of the running application (a backend test fails when it is stale);
* ``__fixtures__/analysis*.json`` and ``history.json``: responses of the real frozen model on images generated
  in code (``backend/tests/images.py``), recorded through the real API with a temporary database. The frontend
  tests render these; no prediction in them is hand-written;
* ``__fixtures__/batch_mixed.json``: a batch of two valid images and one invalid file, recorded the same way.

Run from the repository root.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "backend" / "src"), str(ROOT / "backend")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from tests.images import encode, scene  # noqa: E402

from pixeliq.core.settings import Settings  # noqa: E402
from pixeliq.main import create_app  # noqa: E402

API_DIR = ROOT / "frontend" / "src" / "api"


def openapi_document() -> dict[str, Any]:
    document: dict[str, Any] = create_app(Settings(_env_file=None)).openapi()
    return document


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(payload, indent=2, sort_keys=False) + "\n").encode("utf-8"))


def main() -> int:
    _write(API_DIR / "openapi.json", openapi_document())
    small = np.asarray(cv2.resize(scene(), (320, 240), interpolation=cv2.INTER_AREA), dtype=np.uint8)
    examples = {
        # A clean synthetic scene: the blur presence and severity models disagree on it with this release.
        "analysis_disagreement.json": ("scene.png", encode(scene())),
        "analysis_jpeg.json": ("scene_q30.jpg", encode(scene(seed=3), "JPEG", quality=30)),
        # JPEG quality 75 (as WhatsApp sends): between the training's compression bands, so reliability is limited.
        "analysis_jpeg_gap.json": ("scene_q75.jpg", encode(scene(seed=3), "JPEG", quality=75)),
        "analysis_out_of_distribution.json": (
            "noise.png", encode(np.random.default_rng(0).integers(0, 256, (768, 1024, 3), dtype=np.uint8))),
        "analysis_small.json": ("small.png", encode(small)),
    }
    with tempfile.TemporaryDirectory() as folder:
        settings = Settings(_env_file=None, database_url=f"sqlite:///{(Path(folder) / 'export.db').as_posix()}",
                            model_dir=ROOT / "ml/artifacts/release",
                            reference_path=ROOT / "ml/artifacts/reference/feature_reference.json",
                            regional_reference_path=ROOT / "ml/artifacts/reference/regional_reference.json")
        with TestClient(create_app(settings)) as client:
            for name, (filename, data) in examples.items():
                response = client.post("/api/v1/analyze", files={"file": (filename, data, "application/octet-stream")})
                response.raise_for_status()
                _write(API_DIR / "__fixtures__" / name, response.json())
            _write(API_DIR / "__fixtures__" / "history.json", client.get("/api/v1/analyses").json())
            _write(API_DIR / "__fixtures__" / "model.json", client.get("/api/v1/model").json())
            batch = [("small.png", encode(small)), ("notes.txt", b"not an image"),
                     ("scene_q30.jpg", encode(scene(seed=3), "JPEG", quality=30))]
            response = client.post("/api/v1/analyze/batch",
                                   files=[("files", (name, data, "application/octet-stream")) for name, data in batch])
            response.raise_for_status()
            _write(API_DIR / "__fixtures__" / "batch_mixed.json", response.json())
    print(f"[export] wrote {API_DIR / 'openapi.json'} and fixtures in {API_DIR / '__fixtures__'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
