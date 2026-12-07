"""Static checks of the container configuration, so it cannot drift from the tested environment."""

from __future__ import annotations

import json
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


def test_rate_limit_is_optional_off_by_default_and_answers_with_the_error_envelope() -> None:
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    dockerfile = (ROOT / "frontend/Dockerfile").read_text(encoding="utf-8")
    template = (ROOT / "frontend/nginx/default.conf.template").read_text(encoding="utf-8")
    assert "PIXELIQ_RATE_LIMIT: ${PIXELIQ_RATE_LIMIT:-off}" in compose
    assert "PIXELIQ_RATE_LIMIT=off" in dockerfile
    for name in ("PIXELIQ_RATE_LIMIT_RPM", "PIXELIQ_RATE_LIMIT_BURST"):
        assert f"{name}: ${{{name}:-" in compose and f"{name}=" in dockerfile
    # Only the literal value "on" produces a key; anything else leaves it empty, which nginx does not count.
    rate_map = re.search(r'map "\$\{PIXELIQ_RATE_LIMIT\}" \$pixeliq_rate_key \{(.*?)\}', template, re.S)
    assert rate_map is not None
    assert re.findall(r"^\s*(\S+)\s+(\S+);", rate_map.group(1), re.M) == [
        ("on", "$binary_remote_addr"), ("default", '""')]
    # Applied to the two analysis endpoints only: history, model card and health are never limited.
    limited = re.findall(r"location (= \S+) \{\n\s*limit_req zone=pixeliq_analyze", template)
    assert limited == ["= /api/v1/analyze/batch", "= /api/v1/analyze"]
    assert template.count("limit_req zone=") == 2
    assert "limit_req_status 429;" in template
    body = re.search(r"return 429 '(.*)';", template)
    assert body is not None
    envelope = json.loads(body.group(1).replace("$request_id", "r1"))
    assert envelope["error"]["code"] == "RATE_LIMITED" and envelope["error"]["details"] == {}
    # The dedicated single-analysis location forwards exactly like the general API location.
    single = template.split("location = /api/v1/analyze {", 1)[1].split("\n    }", 1)[0]
    general = template.split("location ~ ^/(api/|health$|ready$) {", 1)[1].split("\n    }", 1)[0]
    assert [line.strip() for line in single.strip().splitlines()[1:]] == [
        line.strip() for line in general.strip().splitlines()]


def test_image_holds_only_the_release_model_and_compose_mounts_it_read_only() -> None:
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "./ml/artifacts/release:/app/ml/artifacts/release:ro" in compose
    assert "./ml/artifacts/reference:/app/ml/artifacts/reference:ro" in compose
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert {"ml/artifacts", "ml/datasets", ".venv", ".env", "data"} <= set(ignored)
    # Of ml/artifacts only the release and its reference come back into the build context (not training runs).
    assert [line for line in ignored if line.startswith("!")] == ["!ml/artifacts/release", "!ml/artifacts/reference"]
    assert ignored.index("!ml/artifacts/release") > ignored.index("ml/artifacts")
    dockerfile = (ROOT / "backend/Dockerfile").read_text(encoding="utf-8")
    assert "COPY --chmod=0755 ml/artifacts/release ml/artifacts/release" in dockerfile
    assert "COPY --chmod=0755 ml/artifacts/reference ml/artifacts/reference" in dockerfile
    assert "HEALTHCHECK" in dockerfile and "PIXELIQ_DATABASE_URL=sqlite:////app/data/pixeliq.db" in dockerfile


def test_backend_never_runs_as_root() -> None:
    dockerfile = (ROOT / "backend/Dockerfile").read_text(encoding="utf-8")
    assert "useradd --uid 10001" in dockerfile and "chown pixeliq:pixeliq /app/data" in dockerfile
    assert 'ENTRYPOINT ["/bin/sh", "/usr/local/bin/pixeliq-entrypoint"]' in dockerfile
    # Compose starts the container as the service user (with all capabilities dropped).
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    backend = compose.split("\n  backend:\n", 1)[1].split("\n  frontend:\n", 1)[0]
    assert '    user: "10001:10001"' in backend and "cap_drop: [ALL]" in backend
    # Started as root, the entrypoint only fixes the data directory's owner, then drops root before the server.
    script = [line.strip() for line in (ROOT / "backend/docker-entrypoint.sh").read_text(encoding="utf-8")
              .splitlines() if line.strip() and not line.lstrip().startswith("#")]
    assert script == ["set -eu", 'if [ "$(id -u)" = "0" ]; then', "chown -R 10001:10001 /app/data",
                      'exec setpriv --reuid=10001 --regid=10001 --clear-groups --no-new-privs -- "$@"', "fi",
                      'exec "$@"']
