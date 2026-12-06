"""Objects created once in the application lifespan and handed to routes through dependencies."""

from __future__ import annotations

from dataclasses import dataclass, field

from fastapi import Request

from pixeliq.core.errors import DatabaseUnavailableError, ModelUnavailableError
from pixeliq.core.metrics import Metrics
from pixeliq.core.settings import Settings
from pixeliq.db.repository import AnalysisRepository
from pixeliq.db.session import Database
from pixeliq.ml.registry import ModelRelease
from pixeliq.ml.reliability import FeatureReference
from pixeliq.services.analysis import Analyzer
from pixeliq.services.limits import AnalysisGate


@dataclass
class AppServices:
    settings: Settings
    gate: AnalysisGate
    database: Database | None = None
    repository: AnalysisRepository | None = None
    release: ModelRelease | None = None
    reference: FeatureReference | None = None
    analyzer: Analyzer | None = None
    metrics: Metrics = field(default_factory=Metrics)


def get_services(request: Request) -> AppServices:
    services: AppServices = request.app.state.services
    return services


def get_repository(request: Request) -> AnalysisRepository:
    repository = get_services(request).repository
    if repository is None:
        raise DatabaseUnavailableError("The analysis history database is unavailable.")
    return repository


def get_analyzer(request: Request) -> Analyzer:
    analyzer = get_services(request).analyzer
    if analyzer is None:
        raise ModelUnavailableError("The model is not loaded.")
    return analyzer
