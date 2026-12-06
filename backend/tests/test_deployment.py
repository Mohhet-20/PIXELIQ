"""Static checks of the container configuration, so it cannot drift from the tested environment."""

from __future__ import annotations

import re
from pathlib import Path

from pixeliq.core.settings import Settings
from pixeliq.main import MULTIPART_OVERHEAD_BYTES

ROOT = Path(__file__).resolve().parents[2]


def _pins(path: Path) -> dict[str, str]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, version = line.split("==")
            pins[re.sub(r"[-_.]+", "-", name).lower()] = version.strip()
    return pins


def test_container_pins_equal_the_tested_requirements() -> None:
    runtime = _pins(ROOT / "docker/requirements-backend.txt")
    tested = {**_pins(ROOT / "ml/requirements.txt"), **_pins(ROOT / "backend/requirements.txt")}
    assert runtime, "no runtime pins"
    for name, version in runtime.items():
        assert tested.get(name) == version, f"{name}=={version} is not the tested pin ({tested.get(name)})"
    # Test, lint and type-check tools stay out of the image.
    assert not {"pytest", "pytest-cov", "ruff", "mypy", "httpx2"} & set(runtime)


def test_runtime_pins_cover_what_the_service_imports() -> None:
    runtime = set(_pins(ROOT / "docker/requirements-backend.txt"))
    needed = {"numpy", "opencv-python-headless", "pillow", "scikit-learn", "scipy", "joblib", "threadpoolctl",
              "cloudpickle", "narwhals", "fastapi", "uvicorn", "python-multipart", "pydantic-settings", "sqlalchemy",
              "starlette", "pydantic", "pydantic-core", "opentelemetry-api"}
    assert needed <= runtime


def test_proxy_body_limit_matches_the_backend_limit() -> None:
    allowance_kib = (Settings(_env_file=None).max_upload_bytes + MULTIPART_OVERHEAD_BYTES) // 1024
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    dockerfile = (ROOT / "frontend/Dockerfile").read_text(encoding="utf-8")
    assert f"PIXELIQ_PROXY_MAX_BODY:-{allowance_kib}k" in compose
    assert f"PIXELIQ_PROXY_MAX_BODY={allowance_kib}k" in dockerfile
    template = (ROOT / "frontend/nginx/default.conf.template").read_text(encoding="utf-8")
    assert "client_max_body_size ${PIXELIQ_PROXY_MAX_BODY};" in template
    batch_kib = (Settings(_env_file=None).max_batch_bytes + MULTIPART_OVERHEAD_BYTES) // 1024
    assert f"PIXELIQ_PROXY_MAX_BATCH_BODY:-{batch_kib}k" in compose
    assert f"PIXELIQ_PROXY_MAX_BATCH_BODY={batch_kib}k" in dockerfile
    assert "client_max_body_size ${PIXELIQ_PROXY_MAX_BATCH_BODY};" in template
    assert "proxy_request_buffering on;" in template


def test_model_artifacts_are_mounted_read_only_not_baked_in() -> None:
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "./ml/artifacts/release:/app/ml/artifacts/release:ro" in compose
    assert "./ml/artifacts/reference:/app/ml/artifacts/reference:ro" in compose
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert {"ml/artifacts", "ml/datasets", ".venv", ".env", "data"} <= set(ignored)
    dockerfile = (ROOT / "backend/Dockerfile").read_text(encoding="utf-8")
    assert "USER pixeliq" in dockerfile and "HEALTHCHECK" in dockerfile
