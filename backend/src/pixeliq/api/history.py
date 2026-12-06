"""Analysis history and the model card."""

from __future__ import annotations

import json
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query

from pixeliq.api.dependencies import AppServices, get_repository, get_services
from pixeliq.core.errors import ModelUnavailableError, NotFoundError
from pixeliq.db.repository import AnalysisRepository, HistoryFilter, as_utc
from pixeliq.schemas.analysis import AnalysisResult, DefectType, QualityClass, QualityResult
from pixeliq.schemas.errors import error_responses
from pixeliq.schemas.history import HistoryItem, HistoryPage, ModelCard
from pixeliq.services.limitations import GENERAL_NOTES

router = APIRouter(tags=["history"])


@router.get("/analyses", response_model=HistoryPage, summary="Stored analyses, newest first",
            responses=error_responses(422, 503))
def list_analyses(
    repository: Annotated[AnalysisRepository, Depends(get_repository)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    sort: Annotated[Literal["-created_at", "created_at"], Query()] = "-created_at",
    quality_class: Annotated[QualityClass | None, Query()] = None,
    defect: Annotated[DefectType | None, Query(description="Only analyses where this defect was detected")] = None,
    reliability: Annotated[Literal["supported", "limited", "out_of_distribution"] | None, Query()] = None,
) -> HistoryPage:
    rows, total = repository.list(limit=limit, offset=offset, sort=sort,
                                  filters=HistoryFilter(quality_class=quality_class, defect=defect,
                                                        reliability_status=reliability))
    items = [HistoryItem(
        id=row.id, created_at=as_utc(row.created_at), filename=row.filename, image_format=row.image_format,
        width=row.width, height=row.height, quality_class=row.quality_class,
        quality_probability=row.quality_probability,
        quality_score=QualityResult.model_validate(json.loads(row.result_json)["quality"]).score,
        detected_defects=[d.defect for d in row.defects if d.detected],
        disagreement_count=row.disagreement_count,
        reliability_status=row.reliability_status,
        model_version=row.model_version, processing_time_ms=row.processing_time_ms) for row in rows]
    return HistoryPage(items=items, total=total, limit=limit, offset=offset)


@router.get("/analyses/{analysis_id}", response_model=AnalysisResult, summary="One stored analysis, as returned",
            responses=error_responses(404, 422, 503))
def get_analysis(analysis_id: uuid.UUID,
                 repository: Annotated[AnalysisRepository, Depends(get_repository)]) -> AnalysisResult:
    result = repository.get(str(analysis_id))
    if result is None:
        raise NotFoundError("No analysis exists with this id.")
    return result


@router.get("/model", response_model=ModelCard, summary="The deployed model release", responses=error_responses(503))
def model_card(services: Annotated[AppServices, Depends(get_services)]) -> ModelCard:
    release, reference = services.release, services.reference
    if release is None or reference is None:
        raise ModelUnavailableError("The model is not loaded.")
    metadata = release.metadata
    defect, severity, quality = metadata["defect_model"], metadata["severity_model"], metadata["quality_model"]
    rule = reference.raw["ood_rule"]
    return ModelCard(
        model_version=release.model_version,
        created_at=str(metadata["created_at"]),
        model_sha256=release.model_sha256,
        feature_schema_version=release.feature_schema_version,
        feature_fingerprint=release.feature_fingerprint,
        presence={"family": defect["family"], "calibration": defect["calibration"],
                  "thresholds": defect["thresholds"], "threshold_objective": defect["threshold_objective"]},
        severity={"family": severity["family"], "approach": severity["approach"], "levels": severity["level_names"],
                  "calibrated": False, "decision": severity["decision"]},
        quality={"family": quality["family"], "calibration": quality["calibration"],
                 "classes": list(release.bundle.quality_classes), "decision": quality["decision"]},
        validation_summary={key: value for key, value in metadata["validation"].items()
                            if not key.endswith("_sha256")},
        reliability_rule={"method": rule["method"], "k": rule["k"],
                          "validation_flag_rate": rule["validation_flag_rate"],
                          "k_selection": rule["k_selection"]},
        training_conditions=reference.conditions,
        notes=list(GENERAL_NOTES),
    )
