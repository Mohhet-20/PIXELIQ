"""Settings for running the backend without the nginx proxy: operational endpoints and the in-process rate limit."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pixeliq.api.ratelimit import TokenBucketLimiter
from pixeliq.main import create_app

from .conftest import make_settings

ORIGIN = "https://pixeliq.example.app"


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_metrics_and_api_docs_are_served_by_default(client: TestClient) -> None:
    assert client.get("/metrics").status_code == 200
    assert client.get("/api/v1/docs").status_code == 200
    assert client.get("/api/v1/openapi.json").status_code == 200


def test_metrics_and_api_docs_can_be_switched_off(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, metrics_enabled=False, api_docs_enabled=False)
    with TestClient(create_app(settings)) as client:
        for path in ("/metrics", "/api/v1/docs", "/api/v1/openapi.json"):
            response = client.get(path)
            assert response.status_code == 404, path
            assert response.json()["error"]["code"] == "NOT_FOUND"
        # The service itself is unaffected.
        assert client.get("/ready").status_code == 200
        assert client.get("/api/v1/model").status_code == 200


def test_token_bucket_allows_a_burst_then_refills_at_the_rate() -> None:
    clock = FakeClock()
    limiter = TokenBucketLimiter(rate_per_minute=6, capacity=3, clock=clock)
    assert [limiter.acquire("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    assert limiter.acquire("a") == pytest.approx(10.0)  # one token every 10 s
    assert limiter.acquire("b") == 0.0  # keys are independent
    clock.now += 10.0
    assert limiter.acquire("a") == 0.0
    assert limiter.acquire("a") > 0.0


def test_rate_limit_is_off_by_default(client: TestClient) -> None:
    for _ in range(15):
        assert client.post("/api/v1/analyze").json()["error"]["code"] == "MISSING_FILE"


@pytest.mark.parametrize("overrides", [
    {"rate_limit_per_minute": 1, "rate_limit_burst": 1},
    {"rate_limit_global_per_minute": 1, "rate_limit_global_burst": 1},
], ids=["per-client", "global"])
def test_rate_limit_answers_429_with_the_error_envelope_and_cors(tmp_path: Path, overrides: dict[str, int]) -> None:
    settings = make_settings(tmp_path, cors_origins=ORIGIN, **overrides)
    with TestClient(create_app(settings)) as client:
        headers = {"Origin": ORIGIN}
        # One request plus the burst of one pass the limiter (and fail on their own merits).
        for path in ("/api/v1/analyze", "/api/v1/analyze/batch"):
            assert client.post(path, headers=headers).status_code in (400, 422), path
        for path in ("/api/v1/analyze", "/api/v1/analyze/batch"):
            response = client.post(path, headers=headers)
            assert response.status_code == 429, path
            error = response.json()["error"]
            assert error["code"] == "RATE_LIMITED" and error["details"] == {} and error["request_id"]
            assert int(response.headers["retry-after"]) >= 1
            assert response.headers["access-control-allow-origin"] == ORIGIN
        # Only the analysis endpoints are limited; preflights and reads are not.
        preflight = client.options("/api/v1/analyze", headers={**headers, "Access-Control-Request-Method": "POST"})
        assert preflight.status_code == 200
        assert client.get("/api/v1/analyses").status_code == 200
        assert client.get("/ready").status_code == 200
