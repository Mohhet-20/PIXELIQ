"""The response of ``POST /api/v1/analyze/batch``: one item per uploaded file, in upload order."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from pixeliq.schemas.analysis import AnalysisResult, Schema


class BatchItemError(Schema):
    code: str
    message: str
    details: dict[str, Any]


class BatchItem(Schema):
    index: int = Field(description="Position of the file in the request, from 0")
    filename: str | None = Field(description="Sanitised display name supplied by the client")
    status: Literal["completed", "failed"]
    result: AnalysisResult | None = Field(description="The stored analysis (same as POST /analyze); null if failed")
    error: BatchItemError | None = Field(description="Why this file was not analysed; null if completed")


class BatchResult(Schema):
    total: int
    completed: int
    failed: int
    items: list[BatchItem]
