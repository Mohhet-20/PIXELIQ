"""Pure-ASGI middleware: request ids with one access-log line per request, and the upload body limit."""

from __future__ import annotations

import logging
import re
import time
import uuid
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from pixeliq.api.errors import error_response, internal_error
from pixeliq.core.logging import FIELDS_ATTRIBUTE, request_id_var
from pixeliq.core.metrics import Metrics

logger = logging.getLogger("pixeliq.access")

_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class RequestIdMiddleware:
    """Accept a well-formed ``X-Request-ID`` or generate one; return it, log the request and count it."""

    def __init__(self, app: ASGIApp, metrics: Metrics | None = None) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        supplied = dict(scope.get("headers", [])).get(b"x-request-id", b"").decode("latin-1")
        request_id = supplied if _VALID_REQUEST_ID.match(supplied) else str(uuid.uuid4())
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status = {"code": 500, "started": False}

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                status["code"], status["started"] = message["status"], True
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception as exc:
            # Answer an unhandled error here, while the request id is still set, so the 500 response carries
            # it (header and body) and the logged traceback has it too. Starlette's own handler runs outside
            # this middleware, after the id is gone.
            if status["started"]:
                raise
            await internal_error(exc)(scope, receive, send_with_id)
        finally:
            elapsed = (time.perf_counter() - started) * 1000.0
            path = str(scope.get("path"))
            logger.info("%s %s -> %d in %.1f ms", scope.get("method"), path, status["code"], elapsed,
                        extra={FIELDS_ATTRIBUTE: {"method": scope.get("method"), "path": path,
                                                  "status": status["code"], "duration_ms": round(elapsed, 1)}})
            if self.metrics is not None:
                self.metrics.record_request(path, status["code"], elapsed)
            request_id_var.reset(token)


class _BodyTooLargeError(Exception):
    pass


class UploadLimitMiddleware:
    """Reject request bodies larger than ``max_body_bytes`` on the given paths while they are being received.

    The multipart parser would otherwise spool an arbitrarily large body to disk before the route runs. A
    declared Content-Length above the limit is refused before any byte is read; a chunked body is counted
    and refused as soon as it crosses the limit. The body limit is the upload limit plus ``overhead_bytes`` for
    the multipart envelope; the route re-checks the file size itself. Errors report the configured upload limit.
    """

    def __init__(self, app: ASGIApp, *, paths: tuple[str, ...], max_upload_bytes: int, overhead_bytes: int,
                 limit_name: str = "max_upload_bytes") -> None:
        self.app = app
        self.paths = paths
        self.max_upload_bytes = max_upload_bytes
        self.max_body_bytes = max_upload_bytes + overhead_bytes
        self.limit_name = limit_name

    def _too_large(self) -> Any:
        return error_response(413, "FILE_TOO_LARGE", "The upload exceeds the maximum allowed size.",
                              {self.limit_name: self.max_upload_bytes})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") not in self.paths:
            await self.app(scope, receive, send)
            return
        declared = dict(scope.get("headers", [])).get(b"content-length")
        if declared is not None:
            try:
                too_large = int(declared) > self.max_body_bytes
            except ValueError:
                too_large = False
            if too_large:
                await self._too_large()(scope, receive, send)
                return
        state = {"received": 0, "overflow": False, "replaced": False}

        async def counting_receive() -> Message:
            message = await receive()
            if message["type"] == "http.request":
                state["received"] += len(message.get("body", b""))
                if state["received"] > self.max_body_bytes:
                    state["overflow"] = True
                    raise _BodyTooLargeError
            return message

        async def replacing_send(message: Message) -> None:
            # After an overflow the framework answers with its own body-parsing error; send the 413 instead.
            if not state["overflow"]:
                await send(message)
                return
            if message["type"] == "http.response.start" and not state["replaced"]:
                state["replaced"] = True
                await self._too_large()(scope, receive, send)

        try:
            await self.app(scope, counting_receive, replacing_send)
        except _BodyTooLargeError:
            if not state["replaced"]:
                state["replaced"] = True
                await self._too_large()(scope, receive, send)
