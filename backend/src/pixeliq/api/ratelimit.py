"""Optional in-process rate limit on the analysis endpoints (token buckets, pure ASGI).

The Docker Compose stack limits analysis requests in nginx. Where the backend is reached without that proxy (for
example on a hosting platform), this middleware applies the same kind of limit itself: each client address may
start ``per_minute`` analysis requests a minute plus a burst of ``burst``, and an optional global bucket caps all
clients together. The client address is the one uvicorn resolves from the proxy headers, which a client can
forge; the global bucket does not depend on it. Rejected requests get ``429 RATE_LIMITED`` with ``Retry-After``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from starlette.types import ASGIApp, Receive, Scope, Send

from pixeliq.api.errors import error_response

# Bucket table size at which full (idle) client buckets are dropped.
_PRUNE_AT = 10_000


@dataclass
class _Bucket:
    tokens: float
    updated: float


class TokenBucketLimiter:
    """``rate_per_minute`` tokens a minute, at most ``capacity`` stored; one token per request, per key."""

    def __init__(self, rate_per_minute: int, capacity: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.rate = rate_per_minute / 60.0
        self.capacity = float(capacity)
        self.clock = clock
        self.buckets: dict[str, _Bucket] = {}

    def acquire(self, key: str) -> float:
        """Take a token for ``key``; return 0 if allowed, otherwise the seconds until a token is available."""
        now = self.clock()
        bucket = self.buckets.get(key)
        if bucket is None:
            if len(self.buckets) >= _PRUNE_AT:
                self._prune(now)
            bucket = self.buckets[key] = _Bucket(self.capacity, now)
        else:
            bucket.tokens = min(self.capacity, bucket.tokens + (now - bucket.updated) * self.rate)
            bucket.updated = now
        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return 0.0
        return (1.0 - bucket.tokens) / self.rate

    def _prune(self, now: float) -> None:
        for key in [key for key, bucket in self.buckets.items()
                    if bucket.tokens + (now - bucket.updated) * self.rate >= self.capacity]:
            del self.buckets[key]


class RateLimitMiddleware:
    """Apply the per-client and the global bucket (each optional) to POST requests on ``paths``."""

    def __init__(self, app: ASGIApp, *, paths: tuple[str, ...], per_minute: int, burst: int,
                 global_per_minute: int, global_burst: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.app = app
        self.paths = paths
        # As in nginx (limit_req ... burst=N nodelay): one request plus the burst may arrive at once.
        self.client = TokenBucketLimiter(per_minute, burst + 1, clock) if per_minute > 0 else None
        self.overall = TokenBucketLimiter(global_per_minute, global_burst + 1, clock) if global_per_minute > 0 else None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST" or scope.get("path") not in self.paths:
            await self.app(scope, receive, send)
            return
        wait = 0.0
        if self.client is not None:
            client = scope.get("client")
            wait = self.client.acquire(client[0] if client else "unknown")
        if wait == 0.0 and self.overall is not None:
            wait = self.overall.acquire("*")
        if wait > 0.0:
            response = error_response(429, "RATE_LIMITED",
                                      "Too many analysis requests. Wait a moment and try again.", {},
                                      {"Retry-After": str(max(1, math.ceil(wait)))})
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)
