"""Lightweight in-process metrics, served as JSON at ``GET /metrics``.

Counts since the process started: requests by route and status class with latency percentiles (over the last
``LATENCY_WINDOW`` requests of each route), analyses completed and failed by error code, and batch requests.
No external system is needed. Values reset when the process restarts and cover one worker process only.
"""

from __future__ import annotations

import re
import threading
import time
from collections import Counter, defaultdict, deque
from typing import Any

LATENCY_WINDOW = 1000
_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_KNOWN = {"/health", "/ready", "/metrics", "/api/v1/analyze", "/api/v1/analyze/batch", "/api/v1/analyses",
          "/api/v1/analyses/{id}", "/api/v1/model", "/api/v1/openapi.json", "/api/v1/docs"}


def route_of(path: str) -> str:
    """A bounded set of route labels: ids are replaced and unknown paths are grouped."""
    route = _UUID.sub("{id}", path)
    if route.startswith("/api/v1/analyses/"):
        route = "/api/v1/analyses/{id}"
    return route if route in _KNOWN else "other"


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return round(ordered[index], 1)


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._requests: Counter[tuple[str, str]] = Counter()
        self._latency: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=LATENCY_WINDOW))
        self._analyses_completed = 0
        self._analyses_failed: Counter[str] = Counter()
        self._batches = 0
        self._batch_files = 0

    def record_request(self, path: str, status: int, duration_ms: float) -> None:
        route = route_of(path)
        with self._lock:
            self._requests[(route, f"{status // 100}xx")] += 1
            self._latency[route].append(duration_ms)

    def record_analysis(self, error_code: str | None = None) -> None:
        with self._lock:
            if error_code is None:
                self._analyses_completed += 1
            else:
                self._analyses_failed[error_code] += 1

    def record_batch(self, files: int) -> None:
        with self._lock:
            self._batches += 1
            self._batch_files += files

    def snapshot(self, **live: Any) -> dict[str, Any]:
        with self._lock:
            routes: dict[str, Any] = {}
            for (route, status_class), count in sorted(self._requests.items()):
                entry = routes.setdefault(route, {"requests": 0, "by_status_class": {}})
                entry["requests"] += count
                entry["by_status_class"][status_class] = count
            for route, entry in routes.items():
                window = list(self._latency[route])
                entry["latency_ms"] = {"window": len(window), "p50": _percentile(window, 0.5),
                                       "p95": _percentile(window, 0.95), "max": round(max(window), 1)}
            return {
                "uptime_seconds": round(time.monotonic() - self._started, 1),
                "requests_total": sum(self._requests.values()),
                "routes": routes,
                "analyses": {"completed": self._analyses_completed,
                             "failed": sum(self._analyses_failed.values()),
                             "failed_by_code": dict(sorted(self._analyses_failed.items()))},
                "batches": {"requests": self._batches, "files": self._batch_files},
                **live,
            }
