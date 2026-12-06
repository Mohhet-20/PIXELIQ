"""Shared fixtures. API tests run the real frozen release from ``ml/artifacts/release`` (no fake model)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pixeliq.core.settings import Settings
from pixeliq.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASE_DIR = REPO_ROOT / "ml" / "artifacts" / "release"
REFERENCE_PATH = REPO_ROOT / "ml" / "artifacts" / "reference" / "feature_reference.json"
REGIONAL_REFERENCE_PATH = REPO_ROOT / "ml" / "artifacts" / "reference" / "regional_reference.json"


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "env": "test",
        "model_dir": RELEASE_DIR,
        "reference_path": REFERENCE_PATH,
        "regional_reference_path": REGIONAL_REFERENCE_PATH,
        "database_url": f"sqlite:///{(tmp_path / 'pixeliq-test.db').as_posix()}",
        "log_level": "WARNING",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings), raise_server_exceptions=False) as test_client:
        yield test_client
