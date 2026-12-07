"""Application factory and lifespan.

Run from the repository root (so that ``ml`` is importable and the default paths resolve)::

    .venv/Scripts/python -m uvicorn pixeliq.main:create_app --factory --app-dir backend/src --port 8000

The model release is loaded and verified once, before the first request is accepted. If it cannot be
verified, startup fails with the reason in the log: the service never answers with an unverified model.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from pixeliq import __version__
from pixeliq.api import analyze, health, history
from pixeliq.api.dependencies import AppServices
from pixeliq.api.errors import install_error_handlers
from pixeliq.api.middleware import RequestIdMiddleware, UploadLimitMiddleware
from pixeliq.api.ratelimit import RateLimitMiddleware
from pixeliq.core.logging import configure_logging
from pixeliq.core.settings import Settings
from pixeliq.db.repository import AnalysisRepository
from pixeliq.db.session import Database
from pixeliq.ml.regional import load_regional_reference
from pixeliq.ml.registry import load_release
from pixeliq.ml.reliability import load_reference
from pixeliq.services.analysis import Analyzer
from pixeliq.services.limits import AnalysisGate

logger = logging.getLogger(__name__)

API_PREFIX = "/api/v1"
# Allowance for the multipart envelope (boundaries, part headers) on top of the file-size limit.
MULTIPART_OVERHEAD_BYTES = 64 * 1024


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level, settings.log_format)
    gate = AnalysisGate(settings.max_concurrent_analyses, settings.max_waiting_analyses,
                        settings.queue_timeout_seconds)
    services = AppServices(settings=settings, gate=gate)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # OpenCV's thread pool is process-global; it is set once here (docs/feature-extraction.md §10).
        cv2.setNumThreads(settings.opencv_threads)
        release = load_release(settings.model_dir)
        reference = load_reference(settings.reference_path, release)
        services.release, services.reference = release, reference
        regional = load_regional_reference(settings.regional_reference_path, release.feature_fingerprint)
        services.analyzer = Analyzer(release=release, reference=reference, preprocessing=settings.preprocessing,
                                     regional=regional, inference_threads=settings.inference_threads)
        database = Database(settings.database_url)
        database.initialise()
        services.database, services.repository = database, AnalysisRepository(database)
        app.state.services = services
        logger.info("PIXELIQ %s ready (env %s)", __version__, settings.env)
        yield
        services.release = services.reference = services.analyzer = None
        if services.database is not None:
            services.database.dispose()
        services.database = services.repository = None

    app = FastAPI(
        title="PIXELIQ API",
        version=__version__,
        summary="Image quality and defect analysis with a frozen, locally run model.",
        openapi_url=f"{API_PREFIX}/openapi.json" if settings.api_docs_enabled else None,
        docs_url=f"{API_PREFIX}/docs" if settings.api_docs_enabled else None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.services = services
    install_error_handlers(app)
    app.include_router(health.router)
    if settings.metrics_enabled:
        app.include_router(health.metrics_router)
    app.include_router(analyze.router, prefix=API_PREFIX)
    app.include_router(history.router, prefix=API_PREFIX)
    # Inside CORS, so a 429 still carries the CORS headers and the browser can read the error.
    app.add_middleware(RateLimitMiddleware, paths=(f"{API_PREFIX}/analyze", f"{API_PREFIX}/analyze/batch"),
                       per_minute=settings.rate_limit_per_minute, burst=settings.rate_limit_burst,
                       global_per_minute=settings.rate_limit_global_per_minute,
                       global_burst=settings.rate_limit_global_burst)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "X-Request-ID"], expose_headers=["X-Request-ID", "Location"])
    app.add_middleware(UploadLimitMiddleware, paths=(f"{API_PREFIX}/analyze",),
                       max_upload_bytes=settings.max_upload_bytes, overhead_bytes=MULTIPART_OVERHEAD_BYTES)
    app.add_middleware(UploadLimitMiddleware, paths=(f"{API_PREFIX}/analyze/batch",),
                       max_upload_bytes=settings.max_batch_bytes, overhead_bytes=MULTIPART_OVERHEAD_BYTES,
                       limit_name="max_batch_bytes")
    app.add_middleware(RequestIdMiddleware, metrics=services.metrics)
    return app
