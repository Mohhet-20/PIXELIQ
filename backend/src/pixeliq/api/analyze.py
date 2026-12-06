"""``POST /api/v1/analyze``: one uploaded image -> one stored analysis."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Response, UploadFile

from pixeliq.api.dependencies import AppServices, get_analyzer, get_repository, get_services
from pixeliq.core.errors import AppError
from pixeliq.db.repository import AnalysisRepository
from pixeliq.schemas.analysis import AnalysisResult
from pixeliq.schemas.errors import error_responses
from pixeliq.services.analysis import Analyzer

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
    with services.gate.slot():
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise AppError("The upload exceeds the maximum allowed size.", code="FILE_TOO_LARGE",
                           status_code=413, details={"max_upload_bytes": limit})
        result = analyzer.analyze(data, file.filename)
    repository.save(result)  # one transaction; on failure nothing is stored and the request fails with 503
    response.headers["Location"] = f"/api/v1/analyses/{result.id}"
    return result
