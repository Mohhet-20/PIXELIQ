"""One error envelope for every failure: ``{"error": {"code", "message", "details", "request_id"}}``.

Messages are safe to display. Exception text, stack traces and file paths go to the log only.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from pixeliq.core.errors import AppError
from pixeliq.core.logging import request_id_var

logger = logging.getLogger(__name__)

_HTTP_CODES = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED", 413: "FILE_TOO_LARGE"}


def error_response(status_code: int, code: str, message: str, details: dict[str, Any] | None = None,
                   headers: dict[str, str] | None = None) -> JSONResponse:
    body = {"error": {"code": code, "message": message, "details": details or {},
                      "request_id": request_id_var.get()}}
    return JSONResponse(status_code=status_code, content=body, headers=headers)


async def _app_error(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AppError)
    headers = {"Retry-After": "5"} if exc.status_code == 503 else None
    return error_response(exc.status_code, exc.code, exc.message, exc.details, headers)


async def _validation_error(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    problems = [{"location": [str(part) for part in error.get("loc", ())], "message": str(error.get("msg", ""))}
                for error in exc.errors()]
    return error_response(422, "VALIDATION_ERROR", "The request parameters are invalid.", {"problems": problems})


async def _http_error(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = _HTTP_CODES.get(exc.status_code, "HTTP_ERROR")
    message = {404: "The requested resource does not exist.",
               405: "This method is not allowed for this resource."}.get(exc.status_code, "Request failed.")
    return error_response(exc.status_code, code, message)


def internal_error(exc: BaseException) -> JSONResponse:
    """Log ``exc`` with its traceback and return the generic 500 envelope (no exception text in the body)."""
    logger.error("unhandled error: %s", type(exc).__name__, exc_info=exc)
    return error_response(500, "INTERNAL_ERROR", "An unexpected error occurred. The request id identifies it in "
                                                 "the server log.")


async def _unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
    # Normally unreachable for HTTP: RequestIdMiddleware answers first so the response and the log line carry
    # the request id. Kept as the last line of defence.
    return internal_error(exc)


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, _app_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(Exception, _unexpected_error)
