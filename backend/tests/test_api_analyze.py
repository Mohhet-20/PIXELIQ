"""POST /api/v1/analyze with the real frozen model: result structure, fidelity, validation and limits."""

from __future__ import annotations

from pathlib import Path
from typing import Any, get_args

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ml.features import FEATURE_NAMES, extract_features_from_bytes
from ml.training.targets import DEFECTS
from pixeliq.main import create_app
from pixeliq.ml.registry import load_release
from pixeliq.schemas.analysis import (
    LEGACY_SCORE_DEFINITION,
    QUALITY_SCORE_DEFINITION,
    AnalysisResult,
    QualityResult,
    quality_score,
)
from pixeliq.services.analysis import _agreement, sanitize_filename

from .conftest import RELEASE_DIR, make_settings
from .images import encode, png_with_declared_size, scene

LEVELS = ["none", "mild", "moderate", "severe"]


def _post(client: TestClient, data: bytes, name: str = "photo.png", content_type: str = "image/png") -> Any:
    return client.post("/api/v1/analyze", files={"file": (name, data, content_type)})


def test_analysis_result_structure(client: TestClient) -> None:
    response = _post(client, encode(scene()))
    assert response.status_code == 201, response.text
    body = response.json()
    result = AnalysisResult.model_validate(body)
    assert response.headers["location"] == f"/api/v1/analyses/{result.id}"
    assert [d.type for d in result.defects] == list(DEFECTS)
    for defect in result.defects:
        presence, severity = defect.presence, defect.severity
        assert 0.0 <= presence.probability <= 1.0 and presence.calibrated is True
        assert presence.detected == (presence.probability >= presence.threshold)
        assert severity.calibrated is False and severity.label == LEVELS[severity.level]
        assert list(severity.probabilities) == LEVELS
        assert abs(sum(severity.probabilities.values()) - 1.0) < 1e-9
        assert severity.level == int(np.argmax(list(severity.probabilities.values())))
        assert defect.agreement.consistent == (presence.detected == (severity.level >= 1))
        assert defect.limitations and all(item.source == "measurement" for item in defect.evidence)
    assert abs(sum(result.quality.probabilities.values()) - 1.0) < 1e-9
    probabilities = result.quality.probabilities
    assert result.quality.predicted_class == max(probabilities, key=lambda k: probabilities[k])
    assert [f.name for f in result.features] == list(FEATURE_NAMES)
    assert result.summary.detected_defects == [d.type for d in result.defects if d.presence.detected]
    assert result.summary.disagreements == [d.type for d in result.defects if not d.agreement.consistent]
    release = load_release(RELEASE_DIR)
    assert result.model.version == release.model_version
    assert result.model.feature_fingerprint == release.feature_fingerprint
    assert result.image.format == "PNG" and (result.image.width, result.image.height) == (1024, 768)
    assert result.reliability.status == "supported" and result.reliability.notes
    assert result.processing_time_ms > 0 and "inference" in result.timings_ms


def test_api_outputs_equal_direct_model_inference(client: TestClient) -> None:
    data = encode(scene(seed=3), "JPEG", quality=35)
    body = _post(client, data, "x.jpg", "image/jpeg").json()
    extraction = extract_features_from_bytes(data)
    prediction = load_release(RELEASE_DIR).bundle.predict(extraction.vector()[None, :])
    assert [f["value"] for f in body["features"]] == extraction.vector().tolist()
    for j, defect in enumerate(body["defects"]):
        assert defect["presence"]["probability"] == float(prediction.defect_probabilities[0, j])
        assert defect["presence"]["detected"] == bool(prediction.defect_decisions[0, j])
        assert defect["severity"]["level"] == int(prediction.severity[0, j])
        assert list(defect["severity"]["probabilities"].values()) == prediction.severity_probabilities[0, j].tolist()
    assert list(body["quality"]["probabilities"].values()) == prediction.quality_probabilities[0].tolist()
    assert body["quality"]["predicted_class"] == prediction.quality_class[0]
    acceptable = prediction.quality_classes.index("ACCEPTABLE")
    degraded = prediction.quality_classes.index("DEGRADED")
    assert body["quality"]["score"] == pytest.approx(100.0 * float(prediction.quality_probabilities[0, acceptable])
                                                     + 50.0 * float(prediction.quality_probabilities[0, degraded]),
                                                     abs=1e-9)
    assert "not a human perceptual quality rating" in body["quality"]["score_definition"]


def test_real_disagreement_is_reported_not_reconciled(client: TestClient) -> None:
    # With this release, the clean synthetic scene gets a blur severity above none while the blur presence
    # probability stays below its threshold. Both raw outputs must be returned and the disagreement flagged.
    body = _post(client, encode(scene())).json()
    blur = next(d for d in body["defects"] if d["type"] == "blur")
    assert blur["presence"]["detected"] is False and blur["severity"]["level"] >= 1
    assert blur["agreement"]["status"] == "severity_without_presence" and blur["agreement"]["consistent"] is False
    assert "blur" in body["summary"]["disagreements"] and "blur" not in body["summary"]["detected_defects"]


@pytest.mark.parametrize(("detected", "level", "status"), [
    (True, 2, "consistent_present"), (False, 0, "consistent_absent"),
    (True, 0, "presence_without_severity"), (False, 3, "severity_without_presence")])
def test_agreement_rule(detected: bool, level: int, status: str) -> None:
    agreement = _agreement(detected, level)
    assert agreement.status == status and agreement.consistent == status.startswith("consistent")


def test_spoofed_extension_is_ignored(client: TestClient) -> None:
    body = _post(client, encode(scene(seed=1)), "holiday.jpg", "image/jpeg").json()
    assert body["image"]["format"] == "PNG" and body["image"]["filename"] == "holiday.jpg"


def test_filename_is_sanitised() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("C:\\Users\\x\\photo\x00.png") == "photo.png"
    assert sanitize_filename("") is None and len(sanitize_filename("a" * 500) or "") == 200


def _error(response: Any, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    error: dict[str, Any] = response.json()["error"]
    assert error["code"] == code and error["request_id"] == response.headers["x-request-id"]
    text = response.text.lower()
    assert "traceback" not in text and "site-packages" not in text and "pixeliq\\" not in text
    return error


def test_missing_and_empty_uploads(client: TestClient) -> None:
    _error(client.post("/api/v1/analyze"), 400, "MISSING_FILE")
    _error(_post(client, b""), 400, "EMPTY_FILE")


@pytest.mark.parametrize(("data", "status", "code"), [
    (b"this is plain text, not an image" * 10, 415, "UNSUPPORTED_MEDIA_TYPE"),
    (encode(scene(64, 64), "GIF"), 415, "UNSUPPORTED_MEDIA_TYPE"),
    (encode(scene(256, 256), "TIFF"), 415, "UNSUPPORTED_MEDIA_TYPE"),
    (encode(scene(256, 256), "JPEG")[:2000], 422, "IMAGE_DECODE_FAILED"),
    (b"\x89PNG\r\n\x1a\n" + b"\0" * 200, 422, "IMAGE_DECODE_FAILED"),
    (encode(scene(32, 48)), 422, "IMAGE_TOO_SMALL"),
    (encode(scene(64, 1400)), 422, "UNSUPPORTED_DIMENSIONS"),
    (png_with_declared_size(60_000, 60_000), 422, "IMAGE_TOO_LARGE_PIXELS"),
])
def test_invalid_images_are_rejected(client: TestClient, data: bytes, status: int, code: str) -> None:
    error = _error(_post(client, data), status, code)
    assert "Errno" not in error["message"] and "PIL" not in error["message"]


def test_pixel_limit_is_configurable(tmp_path: Path) -> None:
    with TestClient(create_app(make_settings(tmp_path, max_image_pixels=200_000)),
                    raise_server_exceptions=False) as client:
        error = _error(_post(client, encode(scene(480, 640))), 422, "IMAGE_TOO_LARGE_PIXELS")
        assert error["details"] == {"max_pixels": 200_000}


def test_oversized_upload_is_refused_before_analysis(tmp_path: Path) -> None:
    with TestClient(create_app(make_settings(tmp_path, max_upload_bytes=100_000)),
                    raise_server_exceptions=False) as client:
        big = encode(scene(seed=2))  # about 1.6 MB as PNG
        assert len(big) > 200_000
        declared = _error(_post(client, big), 413, "FILE_TOO_LARGE")
        assert declared["details"] == {"max_upload_bytes": 100_000}  # the configured limit, not the body allowance

        def chunks() -> Any:  # no Content-Length: the middleware must count the streamed body
            for start in range(0, len(big), 65536):
                yield big[start:start + 65536]
        boundary = "pixeliqboundary"
        head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\n"
                f"Content-Type: image/png\r\n\r\n").encode()

        def body() -> Any:
            yield head
            yield from chunks()
            yield f"\r\n--{boundary}--\r\n".encode()
        streamed = client.post("/api/v1/analyze", content=body(),
                               headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        assert _error(streamed, 413, "FILE_TOO_LARGE")["details"] == {"max_upload_bytes": 100_000}


def test_busy_service_refuses_instead_of_queueing(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path, max_concurrent_analyses=1, max_waiting_analyses=0))
    with TestClient(app, raise_server_exceptions=False) as client, app.state.services.gate.slot():
        response = _post(client, encode(scene(256, 256)))
        _error(response, 503, "SERVICE_BUSY")
        assert response.headers["retry-after"] == "5"
    with TestClient(app, raise_server_exceptions=False) as client:
        assert _post(client, encode(scene(256, 256))).status_code == 201


@pytest.mark.parametrize(("image", "status", "condition"), [
    (lambda: np.random.default_rng(0).integers(0, 256, (768, 1024, 3), dtype=np.uint8), "out_of_distribution",
     None),
    (lambda: np.full((768, 1024, 3), 128, dtype=np.uint8), "out_of_distribution", "grayscale_image"),
    (lambda: cv2.cvtColor(scene(), cv2.COLOR_RGB2GRAY), None, "grayscale_image"),
    (lambda: cv2.resize(scene(), (320, 240), interpolation=cv2.INTER_AREA), "limited", "below_training_resolution"),
    (lambda: cv2.resize(scene(), (2048, 1536)), "supported", "downscaled_for_analysis"),
])
def test_reliability_flags(client: TestClient, image: Any, status: str | None, condition: str | None) -> None:
    body = _post(client, encode(image())).json()
    reliability = body["reliability"]
    if status is not None:
        assert reliability["status"] == status
    else:
        assert reliability["status"] in ("limited", "out_of_distribution")
    if condition is not None:
        assert condition in [c["code"] for c in reliability["conditions"]]
    outside = {f["name"] for f in reliability["features_outside_training_range"]}
    assert outside == {f["name"] for f in body["features"] if f["outside_training_range"]}
    if reliability["status"] == "out_of_distribution":
        assert len(outside) >= reliability["out_of_distribution_threshold"]
    # Predictions are kept for unsupported inputs; the status qualifies them.
    assert len(body["defects"]) == 6 and body["quality"]["predicted_class"]


def test_quality_score_is_the_expected_quality_class() -> None:
    probabilities = {"ACCEPTABLE": 0.25, "DEGRADED": 0.5, "DEFECTIVE": 0.25}
    base = {"predicted_class": "DEGRADED", "probabilities": probabilities, "calibration_method": "sigmoid"}
    # 100 x 0.25 + 50 x 0.5 + 0 x 0.25. Results stored before the score existed have no score: it is derived.
    assert QualityResult.model_validate(base).score == 50.0
    assert QualityResult.model_validate({**base, "score": 50.0}).score == 50.0
    with pytest.raises(ValidationError, match="DEGRADED"):  # a score that matches neither definition
        QualityResult.model_validate({**base, "score": 40.0})
    with pytest.raises(ValidationError, match="DEGRADED"):  # the legacy value without the legacy definition
        QualityResult.model_validate({**base, "score": 25.0})
    assert get_args(QualityResult.model_fields["score_definition"].annotation) == (QUALITY_SCORE_DEFINITION,)


def test_results_scored_with_the_legacy_definition_are_rescored_on_read() -> None:
    probabilities = {"ACCEPTABLE": 0.25, "DEGRADED": 0.5, "DEFECTIVE": 0.25}
    legacy = {"predicted_class": "DEGRADED", "probabilities": probabilities, "calibration_method": "sigmoid",
              "score": 25.0, "score_definition": LEGACY_SCORE_DEFINITION}
    upgraded = QualityResult.model_validate(legacy)
    assert upgraded.score == 50.0 and upgraded.score_definition == QUALITY_SCORE_DEFINITION
    with pytest.raises(ValidationError):  # a legacy definition with a value it never produced is refused
        QualityResult.model_validate({**legacy, "score": 30.0})


def test_quality_score_orders_the_classes() -> None:
    def score(a: float, d: float) -> float:
        return quality_score({"ACCEPTABLE": a, "DEGRADED": d, "DEFECTIVE": 1.0 - a - d})

    assert score(1.0, 0.0) == 100.0 and score(0.0, 1.0) == 50.0 and score(0.0, 0.0) == 0.0
    # Moving probability from DEFECTIVE to DEGRADED, or from DEGRADED to ACCEPTABLE, never lowers the score.
    assert score(0.1, 0.6) > score(0.1, 0.3) and score(0.4, 0.3) > score(0.1, 0.6)
