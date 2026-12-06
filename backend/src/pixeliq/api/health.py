"""Liveness (``/health``) and readiness (``/ready``)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from pixeliq import __version__
from pixeliq.api.dependencies import AppServices, get_services
from pixeliq.schemas.health import HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness: the process is serving requests")
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@router.get("/ready", response_model=ReadinessResponse, summary="Readiness: model and database are usable",
            responses={503: {"model": ReadinessResponse, "description": "A dependency is not ready"}})
def ready(services: Annotated[AppServices, Depends(get_services)]) -> JSONResponse:
    release = services.release
    database_ok = services.database is not None and services.database.ping()
    checks = {"model": "ok" if release is not None and services.analyzer is not None else "unavailable",
              "database": "ok" if database_ok else "unavailable"}
    ok = all(value == "ok" for value in checks.values())
    body = ReadinessResponse(
        status="ready" if ok else "not_ready",
        version=__version__,
        checks=checks,
        model_version=release.model_version if release else None,
        feature_fingerprint=release.feature_fingerprint if release else None,
    )
    return JSONResponse(status_code=200 if ok else 503, content=body.model_dump())
