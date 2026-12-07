"""Runtime configuration from ``PIXELIQ_*`` environment variables (and an optional ``.env`` file).

Paths are resolved against the current working directory; the documented way to run the service is from the
repository root, where the defaults point at the committed model release and the git-ignored ``data/`` folder.
Invalid values stop the application at startup.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ml.features.preprocessing import SUPPORTED_FORMATS, PreprocessingConfig

# The frozen model was trained on features computed at this analysis resolution; it is part of the feature
# schema fingerprint and therefore not configurable.
ANALYSIS_LONG_SIDE = 1024


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PIXELIQ_", env_file=".env", env_file_encoding="utf-8",
                                      extra="ignore")

    env: Literal["development", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["text", "json"] = "text"

    # Storage
    database_url: str = "sqlite:///./data/pixeliq.db"

    # Model release and the out-of-distribution reference built for it
    model_dir: Path = Path("ml/artifacts/release")
    reference_path: Path = Path("ml/artifacts/reference/feature_reference.json")
    regional_reference_path: Path = Path("ml/artifacts/reference/regional_reference.json")

    # Upload validation (the extractor enforces the same limits while decoding)
    max_upload_bytes: int = Field(default=15 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)
    # Batch analysis: files per request and their combined size (each file also obeys max_upload_bytes)
    max_batch_files: int = Field(default=10, ge=1, le=100)
    max_batch_bytes: int = Field(default=50 * 1024 * 1024, ge=1024, le=500 * 1024 * 1024)
    max_image_pixels: int = Field(default=50_000_000, ge=4096, le=100_000_000)
    min_image_side: int = Field(default=64, ge=16, le=ANALYSIS_LONG_SIDE)
    max_aspect_ratio: float = Field(default=20.0, ge=1.0, le=100.0)
    allowed_formats: str = "JPEG,PNG,WEBP,BMP"

    # Resource limits
    max_concurrent_analyses: int = Field(default=2, ge=1, le=64)
    max_waiting_analyses: int = Field(default=4, ge=0, le=256)
    queue_timeout_seconds: float = Field(default=15.0, gt=0.0, le=600.0)
    opencv_threads: int = Field(default=1, ge=0, le=64)
    inference_threads: int = Field(default=1, ge=0, le=64)

    # HTTP
    cors_origins: str = "http://localhost:5173"
    # Operational endpoints: /metrics and the interactive API documentation (/api/v1/docs, /api/v1/openapi.json).
    # Turn them off where the service is reachable without a proxy that blocks them.
    metrics_enabled: bool = True
    api_docs_enabled: bool = True
    # Optional in-process limit on the two analysis endpoints, 0 = off (Docker Compose limits in nginx instead).
    # Per client address: rate_limit_per_minute requests a minute plus a burst of rate_limit_burst. The global
    # limit counts all clients together, so it holds even when a client forges its address.
    rate_limit_per_minute: int = Field(default=0, ge=0, le=100_000)
    rate_limit_burst: int = Field(default=10, ge=0, le=100_000)
    rate_limit_global_per_minute: int = Field(default=0, ge=0, le=1_000_000)
    rate_limit_global_burst: int = Field(default=30, ge=0, le=1_000_000)

    @field_validator("allowed_formats")
    @classmethod
    def _check_formats(cls, value: str) -> str:
        formats = [item.strip().upper() for item in value.split(",") if item.strip()]
        if not formats:
            raise ValueError("at least one format must be allowed")
        unknown = sorted(set(formats) - set(SUPPORTED_FORMATS))
        if unknown:
            raise ValueError(f"unsupported formats {unknown}; supported: {list(SUPPORTED_FORMATS)}")
        return ",".join(formats)

    @field_validator("cors_origins")
    @classmethod
    def _check_origins(cls, value: str) -> str:
        for origin in (item.strip() for item in value.split(",") if item.strip()):
            if origin == "*" or not origin.startswith(("http://", "https://")):
                raise ValueError(f"CORS origin {origin!r} must be an explicit http(s) origin (no wildcard)")
        return value

    @model_validator(mode="after")
    def _check_limits(self) -> Settings:
        if self.min_image_side * self.min_image_side > self.max_image_pixels:
            raise ValueError("max_image_pixels must allow at least a min_image_side square")
        return self

    @property
    def allowed_format_list(self) -> tuple[str, ...]:
        return tuple(self.allowed_formats.split(","))

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @cached_property
    def preprocessing(self) -> PreprocessingConfig:
        """The Phase 2 preprocessing limits used for every upload."""
        return PreprocessingConfig(analysis_long_side=ANALYSIS_LONG_SIDE, min_side=self.min_image_side,
                                   max_pixels=self.max_image_pixels, max_file_bytes=self.max_upload_bytes,
                                   max_aspect_ratio=self.max_aspect_ratio,
                                   allowed_formats=self.allowed_format_list)
