"""Domain errors with stable codes. They carry an HTTP status, but only ``api/`` turns them into responses."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """An error whose ``message`` is safe to show to a user."""

    code = "INTERNAL_ERROR"
    status_code = 500

    def __init__(self, message: str, *, code: str | None = None, status_code: int | None = None,
                 details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details: dict[str, Any] = details or {}


class ModelLoadError(RuntimeError):
    """The model release or its reference cannot be trusted. The application refuses to start."""


class ImageRejectedError(AppError):
    """The upload is not an image the service can analyse (code and status depend on the reason)."""

    status_code = 422


class NotFoundError(AppError):
    code = "NOT_FOUND"
    status_code = 404


class ServiceBusyError(AppError):
    code = "SERVICE_BUSY"
    status_code = 503


class ModelUnavailableError(AppError):
    code = "MODEL_UNAVAILABLE"
    status_code = 503


class DatabaseUnavailableError(AppError):
    code = "DATABASE_UNAVAILABLE"
    status_code = 503
