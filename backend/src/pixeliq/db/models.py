"""ORM models.

``analyses`` holds one row per analysis: indexed summary columns for listing and filtering, plus the complete
result JSON exactly as it was returned (``GET /analyses/{id}`` serves it back unchanged). ``analysis_defects``
holds the six per-defect outputs of each analysis for defect filtering. Uploaded image bytes are never stored.

``SCHEMA_VERSION`` is stored in ``pixeliq_schema``. The schema is created on first start; a database written
with a different schema version is refused (decision #7: no automatic migrations).
"""

from __future__ import annotations

import datetime as dt

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

SCHEMA_VERSION = 1


class Base(DeclarativeBase):
    pass


class SchemaInfo(Base):
    __tablename__ = "pixeliq_schema"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False)


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    filename: Mapped[str | None] = mapped_column(String(200))
    image_format: Mapped[str] = mapped_column(String(8), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    image_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    quality_class: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    quality_probability: Mapped[float] = mapped_column(Float, nullable=False)
    detected_count: Mapped[int] = mapped_column(Integer, nullable=False)
    disagreement_count: Mapped[int] = mapped_column(Integer, nullable=False)
    reliability_status: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    feature_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    processing_time_ms: Mapped[float] = mapped_column(Float, nullable=False)
    result_json: Mapped[str] = mapped_column(Text, nullable=False)

    defects: Mapped[list[AnalysisDefect]] = relationship(back_populates="analysis", cascade="all, delete-orphan",
                                                         order_by="AnalysisDefect.position", lazy="selectin")

    __table_args__ = (Index("ix_analyses_created_at_id", "created_at", "id"),)


class AnalysisDefect(Base):
    __tablename__ = "analysis_defects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False,
                                             index=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    defect: Mapped[str] = mapped_column(String(16), nullable=False)
    presence_probability: Mapped[float] = mapped_column(Float, nullable=False)
    detected: Mapped[bool] = mapped_column(Boolean, nullable=False)
    severity_level: Mapped[int] = mapped_column(Integer, nullable=False)
    agreement_status: Mapped[str] = mapped_column(String(32), nullable=False)

    analysis: Mapped[Analysis] = relationship(back_populates="defects")

    __table_args__ = (UniqueConstraint("analysis_id", "defect", name="uq_analysis_defect"),
                      Index("ix_analysis_defects_defect_detected", "defect", "detected"))
