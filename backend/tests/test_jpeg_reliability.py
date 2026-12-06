"""JPEG quantisation between the training's compression bands: reading it, the reliability condition, the API."""

from __future__ import annotations

import io
import tomllib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ml.features import FEATURE_NAMES
from pixeliq.ml import jpeg
from pixeliq.ml.jpeg import JpegQuantisation, read_quantisation
from pixeliq.ml.registry import load_release
from pixeliq.ml.reliability import JPEG_GAP_CONDITION, load_reference
from pixeliq.services.limitations import JPEG_GAP_COMPRESSION_NOTE

from .conftest import REFERENCE_PATH, RELEASE_DIR

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "samples/images/01_clean.png"
METADATA = {"width": 1024, "height": 768, "analysis_scale": 1.0, "grayscale_content": False, "has_alpha": False,
            "alpha_transparent_fraction": 0.0, "n_frames": 1, "format": "JPEG"}


def _jpeg(quality: int, encoder: str = "opencv", path: Path = SAMPLE) -> bytes:
    rgb = np.asarray(Image.open(path).convert("RGB"))
    if encoder == "opencv":
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        assert ok
        return bytes(data.tobytes())
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def test_band_edges_match_the_dataset_configuration() -> None:
    bands = tomllib.loads((ROOT / "ml/configs/dataset.toml").read_text("utf-8"))["bands"]["jpeg_quality"]
    assert bands["none"][0] == jpeg.TRAINING_NONE_MIN_QUALITY
    assert bands["mild"][1] - 1 == jpeg.TRAINING_COMPRESSED_MAX_QUALITY


@pytest.mark.parametrize("encoder", ["opencv", "pillow"])
def test_quality_is_read_exactly_for_libjpeg_tables(encoder: str) -> None:
    image = (np.random.default_rng(0).random((32, 32, 3)) * 255).astype(np.uint8)
    for quality in range(1, 101):
        if encoder == "opencv":
            data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
        else:
            buffer = io.BytesIO()
            Image.fromarray(image).save(buffer, "JPEG", quality=quality)
            data = buffer.getvalue()
        found = read_quantisation(data)
        assert found is not None and found.estimated_quality == quality
        assert found.between_training_bands == (46 <= quality <= 87), quality


def test_non_jpeg_and_unreadable_files_give_no_quantisation() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, "PNG")
    assert read_quantisation(buffer.getvalue()) is None
    assert read_quantisation(b"not an image") is None


def test_condition_only_between_the_bands() -> None:
    reference = load_reference(REFERENCE_PATH, load_release(RELEASE_DIR))
    medians = np.array([reference.range_of(name)["median"] for name in FEATURE_NAMES])

    def assess(quantisation: Any) -> Any:
        return reference.assess(medians, {**METADATA, "jpeg_quantisation": quantisation})

    for quality, expected in ((95, False), (88, False), (87, True), (75, True), (46, True), (45, False), (20, False)):
        found = read_quantisation(_jpeg(quality))
        result = assess(found)
        assert (JPEG_GAP_CONDITION in [c.code for c in result.conditions]) == expected, quality
        assert result.status == ("limited" if expected else "supported"), quality
    assert assess(None).status == "supported"
    message = next(c.message for c in assess(JpegQuantisation(29.0, 75, True)).conditions)
    assert "about quality 75" in message and "does not mean the image is defective" in message


def _post(client: TestClient, data: bytes, name: str) -> dict[str, Any]:
    response = client.post("/api/v1/analyze", files={"file": (name, data, "application/octet-stream")})
    assert response.status_code == 201, response.text
    body: dict[str, Any] = response.json()
    return body


def _outputs(body: dict[str, Any]) -> tuple[Any, ...]:
    return (body["quality"], [(d["type"], d["presence"], d["severity"]) for d in body["defects"]])


def test_api_warns_on_a_gap_jpeg_without_changing_any_prediction(client: TestClient,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    data = _jpeg(75)
    warned = _post(client, data, "q75.jpg")
    assert warned["reliability"]["status"] == "limited"
    assert JPEG_GAP_CONDITION in [c["code"] for c in warned["reliability"]["conditions"]]
    compression = next(d for d in warned["defects"] if d["type"] == "compression")
    assert compression["limitations"][0] == JPEG_GAP_COMPRESSION_NOTE
    others = [d for d in warned["defects"] if d["type"] != "compression"]
    assert all(JPEG_GAP_COMPRESSION_NOTE not in d["limitations"] for d in others)
    stored = client.get(f"/api/v1/analyses/{warned['id']}").json()
    assert stored["reliability"] == warned["reliability"]

    monkeypatch.setattr("pixeliq.services.analysis.read_quantisation", lambda _data: None)
    unwarned = _post(client, data, "q75.jpg")
    assert unwarned["reliability"]["status"] == "supported"
    assert _outputs(unwarned) == _outputs(warned)  # the condition qualifies the result; it changes nothing in it


@pytest.mark.parametrize("quality", [95, 30, 15])
def test_api_does_not_warn_inside_the_training_bands(client: TestClient, quality: int) -> None:
    body = _post(client, _jpeg(quality), f"q{quality}.jpg")
    assert JPEG_GAP_CONDITION not in [c["code"] for c in body["reliability"]["conditions"]]
    compression = next(d for d in body["defects"] if d["type"] == "compression")
    assert JPEG_GAP_COMPRESSION_NOTE not in compression["limitations"]
    assert compression["presence"]["detected"] == (quality <= 30)  # strong compression stays detected


def test_png_upload_has_no_jpeg_condition(client: TestClient) -> None:
    body = _post(client, SAMPLE.read_bytes(), SAMPLE.name)
    assert JPEG_GAP_CONDITION not in [c["code"] for c in body["reliability"]["conditions"]]
