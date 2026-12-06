"""Model lifecycle, readiness, health and the error envelope."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ml.features.schema import schema_fingerprint
from pixeliq.core.errors import ModelLoadError
from pixeliq.core.settings import Settings
from pixeliq.main import create_app
from pixeliq.ml.registry import load_release

from .conftest import RELEASE_DIR, make_settings


def _copy_release(tmp_path: Path) -> Path:
    target = tmp_path / "release"
    shutil.copytree(RELEASE_DIR, target)
    return target


def test_release_loads_and_matches_its_metadata() -> None:
    release = load_release(RELEASE_DIR)
    metadata = json.loads((RELEASE_DIR / "metadata.json").read_text("utf-8"))
    assert release.model_version == metadata["model_version"] == release.bundle.model_version
    assert release.feature_fingerprint == schema_fingerprint() == metadata["features"]["schema_fingerprint"]
    assert len(release.bundle.defect_models) == len(release.bundle.severity_models) == 6


def test_ready_reports_model_identity(client: TestClient) -> None:
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready" and body["checks"]["model"] == "ok"
    assert body["model_version"] == load_release(RELEASE_DIR).model_version
    assert body["feature_fingerprint"] == schema_fingerprint()


def test_health_and_request_ids(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200 and response.json()["status"] == "ok"
    assert len(response.headers["x-request-id"]) == 36
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["x-request-id"] == "abc-123"
    hostile = client.get("/health", headers={"X-Request-ID": "bad id\twith spaces"}).headers["x-request-id"]
    assert hostile != "bad id\twith spaces" and len(hostile) == 36


def test_unknown_route_and_method_use_the_error_envelope(client: TestClient) -> None:
    missing = client.get("/api/v1/nothing-here")
    assert missing.status_code == 404
    error = missing.json()["error"]
    assert error["code"] == "NOT_FOUND" and error["request_id"] == missing.headers["x-request-id"]
    assert client.delete("/health").json()["error"]["code"] == "METHOD_NOT_ALLOWED"


def test_openapi_is_served(client: TestClient) -> None:
    schema = client.get("/api/v1/openapi.json").json()
    assert schema["info"]["title"] == "PIXELIQ API" and "/ready" in schema["paths"]


@pytest.mark.parametrize("tamper", ["threshold", "model_byte", "no_freeze", "not_frozen", "old_format"])
def test_invalid_release_refuses_startup(tmp_path: Path, tamper: str) -> None:
    release = _copy_release(tmp_path)
    if tamper == "threshold":
        metadata = json.loads((release / "metadata.json").read_text("utf-8"))
        metadata["defect_model"]["thresholds"]["blur"] = 0.01
        (release / "metadata.json").write_bytes(json.dumps(metadata).encode("utf-8"))
    elif tamper == "model_byte":
        with (release / "model.joblib").open("ab") as handle:
            handle.write(b"\0")
    elif tamper == "no_freeze":
        (release / "freeze.json").unlink()
    elif tamper == "not_frozen":
        freeze = json.loads((release / "freeze.json").read_text("utf-8"))
        freeze["frozen"] = False
        (release / "freeze.json").write_bytes(json.dumps(freeze).encode("utf-8"))
    elif tamper == "old_format":
        metadata = json.loads((release / "metadata.json").read_text("utf-8"))
        metadata["bundle_format_version"] = "1.0"
        (release / "metadata.json").write_bytes(json.dumps(metadata).encode("utf-8"))
    with pytest.raises(ModelLoadError):
        load_release(release)
    app = create_app(make_settings(tmp_path, model_dir=release))
    with pytest.raises(ModelLoadError), TestClient(app):
        pass


def test_missing_release_directory_refuses_startup(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="does not exist"):
        load_release(tmp_path / "absent")


@pytest.mark.parametrize(("field", "value"), [("cors_origins", "*"), ("allowed_formats", "GIF"),
                                              ("min_image_side", 8), ("max_concurrent_analyses", 0)])
def test_invalid_settings_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})  # type: ignore[arg-type]


def test_frontend_openapi_snapshot_is_current(settings: Settings) -> None:
    # The frontend's hand-written types mirror frontend/src/api/openapi.json. Regenerate it with
    # `python backend/scripts/export_frontend_contract.py` whenever a schema changes.
    snapshot = json.loads((RELEASE_DIR.parents[2] / "frontend" / "src" / "api" / "openapi.json").read_text("utf-8"))
    assert snapshot == create_app(settings).openapi()
