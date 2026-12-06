"""Bounded admission for analyses.

At most ``max_concurrent`` analyses run at once and at most ``max_waiting`` more wait for a slot; any further
request is refused immediately with ``SERVICE_BUSY`` (no unbounded queue). A waiting request gives up after
``timeout`` seconds. A running analysis cannot be interrupted (it is CPU-bound library code), so the time limit
applies to waiting, and the image limits bound the work of each analysis.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from pixeliq.core.errors import ServiceBusyError


class AnalysisGate:
    def __init__(self, max_concurrent: int, max_waiting: int, timeout_seconds: float) -> None:
        if max_concurrent < 1 or max_waiting < 0 or timeout_seconds <= 0:
            raise ValueError("invalid analysis limits")
        self.max_concurrent = max_concurrent
        self.max_waiting = max_waiting
        self.timeout_seconds = timeout_seconds
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self._lock = threading.Lock()
        self._admitted = 0

    @property
    def admitted(self) -> int:
        with self._lock:
            return self._admitted

    @contextmanager
    def slot(self) -> Iterator[None]:
        with self._lock:
            if self._admitted >= self.max_concurrent + self.max_waiting:
                raise ServiceBusyError("The service is busy analysing other images. Try again shortly.",
                                       details={"max_concurrent": self.max_concurrent,
                                                "max_waiting": self.max_waiting})
            self._admitted += 1
        try:
            if not self._slots.acquire(timeout=self.timeout_seconds):
                raise ServiceBusyError("Timed out waiting for an analysis slot. Try again shortly.",
                                       details={"waited_seconds": self.timeout_seconds})
            try:
                yield
            finally:
                self._slots.release()
        finally:
            with self._lock:
                self._admitted -= 1
