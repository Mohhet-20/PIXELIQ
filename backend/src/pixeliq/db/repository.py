"""Analysis repository: atomic writes, stable ordering and bounded pagination."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy import Select, func, select
from sqlalchemy.exc import SQLAlchemyError

from pixeliq.db.models import Analysis, AnalysisDefect
from pixeliq.db.session import Database, unavailable
from pixeliq.schemas.analysis import AnalysisResult

SortOrder = Literal["-created_at", "created_at"]


@dataclass(frozen=True)
class HistoryFilter:
    quality_class: str | None = None
    defect: str | None = None
    reliability_status: str | None = None


def as_utc(value: dt.datetime) -> dt.datetime:
    # SQLite returns naive datetimes; every stored value is UTC.
    return value if value.tzinfo else value.replace(tzinfo=dt.UTC)


class AnalysisRepository:
    def __init__(self, database: Database) -> None:
        self.database = database

    def save(self, result: AnalysisResult) -> None:
        """Insert the analysis and its six defect rows in one transaction (all or nothing)."""
        row = Analysis(
            id=result.id,
            created_at=result.created_at.astimezone(dt.UTC),
            filename=result.image.filename,
            image_format=result.image.format,
            width=result.image.width,
            height=result.image.height,
            file_size_bytes=result.image.file_size_bytes,
            image_sha256=result.image.sha256,
            quality_class=result.quality.predicted_class,
            quality_probability=result.quality.probabilities[result.quality.predicted_class],
            detected_count=len(result.summary.detected_defects),
            disagreement_count=len(result.summary.disagreements),
            reliability_status=result.reliability.status,
            model_version=result.model.version,
            feature_fingerprint=result.model.feature_fingerprint,
            processing_time_ms=result.processing_time_ms,
            result_json=result.model_dump_json(),
            defects=[AnalysisDefect(position=position, defect=defect.type,
                                    presence_probability=defect.presence.probability,
                                    detected=defect.presence.detected, severity_level=defect.severity.level,
                                    agreement_status=defect.agreement.status)
                     for position, defect in enumerate(result.defects)],
        )
        try:
            with self.database.session() as session, session.begin():
                session.add(row)
        except SQLAlchemyError as exc:
            raise unavailable(exc) from exc

    def get(self, analysis_id: str) -> AnalysisResult | None:
        try:
            with self.database.session() as session:
                stored = session.get(Analysis, analysis_id)
                payload = stored.result_json if stored is not None else None
        except SQLAlchemyError as exc:
            raise unavailable(exc) from exc
        return AnalysisResult.model_validate_json(payload) if payload is not None else None

    def _filtered(self, query: Select[Any], filters: HistoryFilter) -> Select[Any]:
        if filters.quality_class:
            query = query.where(Analysis.quality_class == filters.quality_class)
        if filters.reliability_status:
            query = query.where(Analysis.reliability_status == filters.reliability_status)
        if filters.defect:
            detected = select(AnalysisDefect.analysis_id).where(AnalysisDefect.defect == filters.defect,
                                                                AnalysisDefect.detected.is_(True))
            query = query.where(Analysis.id.in_(detected))
        return query

    def list(self, *, limit: int, offset: int, sort: SortOrder = "-created_at",
             filters: HistoryFilter | None = None) -> tuple[list[Analysis], int]:
        """One page and the total count. Ties on created_at are ordered by id, so pages never overlap."""
        filters = filters or HistoryFilter()
        if sort == "-created_at":
            order = (Analysis.created_at.desc(), Analysis.id.desc())
        else:
            order = (Analysis.created_at.asc(), Analysis.id.asc())
        try:
            with self.database.session() as session:
                total = session.scalar(self._filtered(select(func.count()).select_from(Analysis), filters))
                rows = session.scalars(self._filtered(select(Analysis), filters).order_by(*order)
                                       .limit(limit).offset(offset)).all()
                for row in rows:
                    _ = row.defects  # loaded (selectin) before the session closes
        except SQLAlchemyError as exc:
            raise unavailable(exc) from exc
        return list(rows), int(total or 0)
