"""Structured logs with request ids, and the /metrics counters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pixeliq.core.metrics import Metrics, route_of
from pixeliq.main import create_app

from .conftest import make_settings
from .images import encode, scene


def test_json_logs_carry_the_request_id_and_access_fields(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    settings = make_settings(tmp_path, log_format="json", log_level="INFO")
    with TestClient(create_app(settings)) as client:
        capsys.readouterr()
        response = client.get("/health", headers={"X-Request-ID": "trace-123"})
        assert response.headers["x-request-id"] == "trace-123"
    records = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    access = [r for r in records if r["logger"] == "pixeliq.access" and r.get("path") == "/health"]
    assert access, records
    assert access[0]["request_id"] == "trace-123" and access[0]["status"] == 200
    assert access[0]["method"] == "GET" and access[0]["duration_ms"] >= 0
    assert {"time", "level", "message"} <= set(access[0])


def test_text_logs_remain_the_default(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with TestClient(create_app(make_settings(tmp_path, log_level="INFO"))) as client:
        capsys.readouterr()
        client.get("/health", headers={"X-Request-ID": "plain-1"})
    line = next(line for line in capsys.readouterr().err.splitlines() if "GET /health" in line)
    assert "[plain-1]" in line and not line.startswith("{")


def test_metrics_count_requests_analyses_and_batches(client: TestClient) -> None:
    client.post("/api/v1/analyze", files={"file": ("a.png", encode(scene(128, 128, seed=1)), "image/png")})
    client.post("/api/v1/analyze", files={"file": ("b.png", b"not an image", "image/png")})
    client.post("/api/v1/analyze/batch", files=[("files", ("c.png", encode(scene(96, 96, seed=2)), "image/png")),
                                                ("files", ("d.png", b"", "image/png"))])
    client.get(f"/api/v1/analyses/{'0' * 8}-0000-0000-0000-{'0' * 12}")
    body = client.get("/metrics").json()
    assert body["analyses"] == {"completed": 2, "failed": 2,
                                "failed_by_code": {"EMPTY_FILE": 1, "UNSUPPORTED_MEDIA_TYPE": 1}}
    assert body["batches"] == {"requests": 1, "files": 2}
    analyze = body["routes"]["/api/v1/analyze"]
    assert analyze["requests"] == 2 and analyze["by_status_class"] == {"2xx": 1, "4xx": 1}
    assert analyze["latency_ms"]["window"] == 2 and analyze["latency_ms"]["p95"] >= analyze["latency_ms"]["p50"]
    assert body["routes"]["/api/v1/analyses/{id}"]["by_status_class"] == {"4xx": 1}
    assert body["gate"]["admitted"] == 0 and body["gate"]["max_concurrent"] == 2
    assert body["model_version"].startswith("pixeliq-") and body["uptime_seconds"] >= 0


def test_route_labels_are_bounded() -> None:
    assert route_of("/api/v1/analyses/3f1c2b4a-1111-4222-8333-444455556666") == "/api/v1/analyses/{id}"
    assert route_of("/api/v1/analyses/not-a-uuid") == "/api/v1/analyses/{id}"
    assert route_of("/some/random/path") == "other" and route_of("/metrics") == "/metrics"
    metrics = Metrics()
    for i in range(1500):
        metrics.record_request("/health", 200, float(i))
    latency = metrics.snapshot()["routes"]["/health"]["latency_ms"]
    assert latency["window"] == 1000 and latency["max"] == 1499.0
