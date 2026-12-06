"""Batch analysis: per-file results and errors, persistence, admission limits and request limits."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pixeliq.core.errors import DatabaseUnavailableError
from pixeliq.main import MULTIPART_OVERHEAD_BYTES, create_app
from pixeliq.schemas.analysis import AnalysisResult

from .conftest import make_settings
from .images import encode, scene

PNG = "image/png"


def _post(client: TestClient, files: list[tuple[str, bytes]]) -> Any:
    return client.post("/api/v1/analyze/batch", files=[("files", (name, data, PNG)) for name, data in files])


def test_mixed_batch_reports_each_file_and_stores_the_valid_ones(client: TestClient) -> None:
    valid_a, valid_b = encode(scene(256, 256, seed=1)), encode(scene(300, 200, seed=2))
    response = _post(client, [("a.png", valid_a), ("notes.png", b"not an image at all"),
                              ("b.png", valid_b), ("empty.png", b"")])
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["total"], body["completed"], body["failed"]) == (4, 2, 2)
    assert [item["index"] for item in body["items"]] == [0, 1, 2, 3]
    assert [item["filename"] for item in body["items"]] == ["a.png", "notes.png", "b.png", "empty.png"]
    assert [item["status"] for item in body["items"]] == ["completed", "failed", "completed", "failed"]
    assert body["items"][1]["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE" and body["items"][1]["result"] is None
    assert body["items"][3]["error"]["code"] == "EMPTY_FILE"
    for item in (body["items"][0], body["items"][2]):
        assert item["error"] is None
        stored = client.get(f"/api/v1/analyses/{item['result']['id']}")
        assert stored.status_code == 200 and stored.json() == item["result"]
    history = client.get("/api/v1/analyses").json()
    assert history["total"] == 2
    assert {row["filename"] for row in history["items"]} == {"a.png", "b.png"}


def test_batch_results_equal_single_analyses(client: TestClient) -> None:
    data = encode(scene(256, 256, seed=5))
    single = client.post("/api/v1/analyze", files={"file": ("x.png", data, PNG)}).json()
    batch = _post(client, [("x.png", data)]).json()["items"][0]["result"]
    for key in ("quality", "defects", "summary", "features", "reliability", "regions", "model", "image"):
        assert batch[key] == single[key], key


def test_batch_request_errors(client: TestClient, tmp_path: Path) -> None:
    response = client.post("/api/v1/analyze/batch", data={"other": "x"})
    assert response.status_code == 400 and response.json()["error"]["code"] == "MISSING_FILE"
    small = encode(scene(64, 64, seed=1))
    too_many = _post(client, [(f"{i}.png", small) for i in range(11)])
    assert too_many.status_code == 400
    assert too_many.json()["error"] == {**too_many.json()["error"], "code": "TOO_MANY_FILES",
                                        "details": {"max_batch_files": 10, "received": 11}}
    assert client.get("/api/v1/analyses").json()["total"] == 0  # nothing analysed when the request is refused


def test_batch_body_limit_and_per_file_limit(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, max_upload_bytes=200_000, max_batch_bytes=300_000)
    with TestClient(create_app(settings)) as client:
        big = encode(scene(400, 400, seed=3), "BMP")  # 480 kB: above the per-file and the batch limit
        response = _post(client, [("big.bmp", big)])
        assert response.status_code == 413
        assert response.json()["error"]["details"] == {"max_batch_bytes": 300_000}
        mid = encode(scene(300, 256, seed=3), "BMP")  # 230 kB: within the batch limit, above the per-file limit
        assert 200_000 < len(mid) < 300_000 - MULTIPART_OVERHEAD_BYTES
        item = _post(client, [("mid.bmp", mid)]).json()["items"][0]
        assert item["status"] == "failed" and item["error"]["code"] == "FILE_TOO_LARGE"


def test_a_database_failure_fails_only_that_file(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    repository = client.app.state.services.repository  # type: ignore[attr-defined]
    original = repository.save
    calls = {"n": 0}

    def flaky(result: AnalysisResult) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise DatabaseUnavailableError("The analysis history database is unavailable.")
        original(result)

    monkeypatch.setattr(repository, "save", flaky)
    files = [("a.png", encode(scene(128, 128, seed=1))), ("b.png", encode(scene(128, 128, seed=2)))]
    body = _post(client, files).json()
    assert [item["status"] for item in body["items"]] == ["failed", "completed"]
    assert body["items"][0]["error"]["code"] == "DATABASE_UNAVAILABLE"
    assert client.get("/api/v1/analyses").json()["total"] == 1


def test_an_unexpected_failure_is_contained(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    analyzer = client.app.state.services.analyzer  # type: ignore[attr-defined]
    original = analyzer.analyze
    calls = {"n": 0}

    def sometimes(data: bytes, filename: str | None) -> AnalysisResult:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom /secret/path")
        result: AnalysisResult = original(data, filename)
        return result

    monkeypatch.setattr(type(analyzer), "analyze", lambda self, data, filename: sometimes(data, filename))
    body = _post(client, [(f"{i}.png", encode(scene(96, 96, seed=i))) for i in range(3)]).json()
    assert [item["status"] for item in body["items"]] == ["completed", "failed", "completed"]
    assert body["items"][1]["error"]["code"] == "INTERNAL_ERROR"
    assert "secret" not in str(body)  # exception text is logged, never returned


def test_batch_files_take_one_gate_slot_at_a_time(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = client.app.state.services.gate  # type: ignore[attr-defined]
    analyzer = client.app.state.services.analyzer  # type: ignore[attr-defined]
    original = analyzer.analyze
    seen: list[int] = []
    lock = threading.Lock()

    def observed(data: bytes, filename: str | None) -> AnalysisResult:
        with lock:
            seen.append(gate.admitted)
        result: AnalysisResult = original(data, filename)
        return result

    monkeypatch.setattr(type(analyzer), "analyze", lambda self, data, filename: observed(data, filename))
    body = _post(client, [(f"{i}.png", encode(scene(96, 96, seed=i))) for i in range(4)]).json()
    assert body["completed"] == 4 and seen == [1, 1, 1, 1]
    assert gate.admitted == 0


def test_a_busy_service_fails_the_waiting_files(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = client.app.state.services.gate  # type: ignore[attr-defined]
    monkeypatch.setattr(gate, "max_concurrent", 0)
    monkeypatch.setattr(gate, "max_waiting", 0)  # every admission is refused at once
    body = _post(client, [("a.png", encode(scene(96, 96, seed=1)))]).json()
    assert body["failed"] == 1 and body["items"][0]["error"]["code"] == "SERVICE_BUSY"
