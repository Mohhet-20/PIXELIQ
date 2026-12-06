"""Logging setup and the per-request id carried through log records.

Two formats (``PIXELIQ_LOG_FORMAT``): ``text``, one readable line per record, and ``json``, one JSON object per
line with ``time``, ``level``, ``logger``, ``request_id`` and ``message`` plus structured fields such as an
access line's ``method``, ``path``, ``status`` and ``duration_ms``. Image bytes and feature values are never
logged.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from contextvars import ContextVar
from typing import Any, Literal

request_id_var: ContextVar[str] = ContextVar("pixeliq_request_id", default="-")

LogFormat = Literal["text", "json"]
# Structured fields a record may carry (``logger.info(..., extra={"fields": {...}})``).
FIELDS_ATTRIBUTE = "fields"


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": dt.datetime.fromtimestamp(record.created, dt.UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        fields = getattr(record, FIELDS_ATTRIBUTE, None)
        if isinstance(fields, dict):
            payload.update({key: value for key, value in fields.items() if key not in payload})
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str, log_format: LogFormat = "text") -> None:
    handler = logging.StreamHandler()
    if log_format == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s"))
    handler.addFilter(RequestIdFilter())
    root = logging.getLogger("pixeliq")
    root.handlers[:] = [handler]
    root.setLevel(level)
    root.propagate = False
