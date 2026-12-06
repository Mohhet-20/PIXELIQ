"""``POST /api/v1/analyze``: one uploaded image -> one stored analysis.

``POST /api/v1/analyze/batch``: several images -> one stored analysis per image, each with its own outcome.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Response, UploadFile

from pixeliq.api.dependencies import AppServices, get_analyzer, get_repository, get_services
from pixeliq.core.errors import AppError, DatabaseUnavailableError, ServiceBusyError
from pixeliq.db.repository import AnalysisRepository
from pixeliq.schemas.analysis import AnalysisResult
from pixeliq.schemas.batch import BatchItem, BatchItemError, BatchResult
from pixeliq.schemas.errors import error_responses
from pixeliq.services.analysis import Analyzer, sanitize_filename

logger = logging.getLogger(__name__)
router = APIRouter(tags=["analysis"])


@router.post("/analyze", status_code=201, response_model=AnalysisResult,
             summary="Analyse one image with the frozen model",
             responses=error_responses(400, 413, 415, 422, 500, 503))
def analyze(response: Response, services: Annotated[AppServices, Depends(get_services)],
            analyzer: Annotated[Analyzer, Depends(get_analyzer)],
            repository: Annotated[AnalysisRepository, Depends(get_repository)],
            file: Annotated[UploadFile | None, File(description="The image (JPEG, PNG, WebP or BMP)")] = None,
            ) -> AnalysisResult:
    # A sync route: FastAPI runs it in its worker thread pool, so CPU-bound analysis never blocks the event loop.
    if file is None:
        raise AppError("No file was uploaded. Send the image in the multipart field 'file'.",
                       code="MISSING_FILE", status_code=400)
    limit = services.settings.max_upload_bytes
    # Admission first: the upload is read into memory only once a running slot is held (at most
    # max_concurrent_analyses at a time); a waiting or refused request keeps its body in the multipart spool.
    try:
        with services.gate.slot():
            data = file.file.read(limit + 1)
            if len(data) > limit:
                raise AppError("The upload exceeds the maximum allowed size.", code="FILE_TOO_LARGE",
                               status_code=413, details={"max_upload_bytes": limit})
            result = analyzer.analyze(data, file.filename)
        repository.save(result)  # one transaction; on failure nothing is stored and the request fails with 503
    except AppError as exc:
        services.metrics.record_analysis(exc.code)
        raise
    except Exception:
        services.metrics.record_analysis("INTERNAL_ERROR")
        raise
    services.metrics.record_analysis()
    response.headers["Location"] = f"/api/v1/analyses/{result.id}"
    return result


def _analyse_one(services: AppServices, analyzer: Analyzer, repository: AnalysisRepository, file: UploadFile,
                 index: int) -> BatchItem:
    """One batch file through the same path as ``POST /analyze``; every failure becomes this item's error."""
    limit = services.settings.max_upload_bytes
    filename = sanitize_filename(file.filename)
    try:
        with services.gate.slot():  # one running slot per file: a batch never holds more than one at a time
            data = file.file.read(limit + 1)
            if len(data) > limit:
                raise AppError("The upload exceeds the maximum allowed size.", code="FILE_TOO_LARGE",
                               status_code=413, details={"max_upload_bytes": limit})
            result = analyzer.analyze(data, file.filename)
        repository.save(result)
    except AppError as exc:
        level = logging.WARNING if isinstance(exc, (ServiceBusyError, DatabaseUnavailableError)) else logging.INFO
        logger.log(level, "batch item %d failed: %s", index, exc.code)
        services.metrics.record_analysis(exc.code)
        return BatchItem(index=index, filename=filename, status="failed", result=None,
                         error=BatchItemError(code=exc.code, message=exc.message, details=exc.details))
    except Exception:  # an unexpected failure of one file must not lose the others' results
        logger.exception("batch item %d failed unexpectedly", index)
        services.metrics.record_analysis("INTERNAL_ERROR")
        return BatchItem(index=index, filename=filename, status="failed", result=None,
                         error=BatchItemError(code="INTERNAL_ERROR", details={},
                                              message="An unexpected error occurred while analysing this file."))
    services.metrics.record_analysis()
    return BatchItem(index=index, filename=filename, status="completed", result=result, error=None)


@router.post("/analyze/batch", status_code=200, response_model=BatchResult,
             summary="Analyse several images; each file succeeds or fails on its own",
             responses=error_responses(400, 413, 500, 503))
def analyze_batch(services: Annotated[AppServices, Depends(get_services)],
                  analyzer: Annotated[Analyzer, Depends(get_analyzer)],
                  repository: Annotated[AnalysisRepository, Depends(get_repository)],
                  files: Annotated[list[UploadFile] | None,
                                   File(description="The images, repeated in the multipart field 'files'")] = None,
                  ) -> BatchResult:
    # Files are analysed one after another, each admitted by the same gate as a single upload and stored in its
    # own transaction. A file that fails (invalid image, busy service, database error) does not stop the rest.
    if not files:
        raise AppError("No file was uploaded. Send the images in the multipart field 'files'.",
                       code="MISSING_FILE", status_code=400)
    maximum = services.settings.max_batch_files
    if len(files) > maximum:
        raise AppError(f"A batch can contain at most {maximum} files.", code="TOO_MANY_FILES", status_code=400,
                       details={"max_batch_files": maximum, "received": len(files)})
    services.metrics.record_batch(len(files))
    items = [_analyse_one(services, analyzer, repository, file, index) for index, file in enumerate(files)]
    completed = sum(item.status == "completed" for item in items)
    logger.info("batch of %d analysed: %d completed, %d failed", len(items), completed, len(items) - completed)
    return BatchResult(total=len(items), completed=completed, failed=len(items) - completed, items=items)
