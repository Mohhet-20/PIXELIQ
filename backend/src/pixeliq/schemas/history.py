from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel

from pixeliq.schemas.analysis import DefectType, QualityClass


class HistoryItem(BaseModel):
    id: str
    created_at: dt.datetime
    filename: str | None
    image_format: str
    width: int
    height: int
    quality_class: QualityClass
    quality_probability: float
    detected_defects: list[DefectType]
    disagreement_count: int
    reliability_status: Literal["supported", "limited", "out_of_distribution"]
    model_version: str
    processing_time_ms: float


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    total: int
    limit: int
    offset: int


class ModelCard(BaseModel):
    """What the deployed release is, read from its metadata and feature reference (no hard-coded numbers)."""

    model_version: str
    created_at: str
    model_sha256: str
    feature_schema_version: str
    feature_fingerprint: str
    presence: dict[str, Any]
    severity: dict[str, Any]
    quality: dict[str, Any]
    validation_summary: dict[str, Any]
    reliability_rule: dict[str, Any]
    training_conditions: dict[str, Any]
    notes: list[str]
