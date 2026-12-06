"""The OpenMP thread limit around inference changes speed only, never a result (pixeliq.ml.threads)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from threadpoolctl import threadpool_info

from pixeliq.core.settings import Settings
from pixeliq.ml.threads import inference_thread_limit
from pixeliq.schemas.analysis import AnalysisResult
from pixeliq.services.analysis import Analyzer

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = sorted((ROOT / "samples/images").glob("*.png"))


def _without_run_details(result: AnalysisResult) -> str:
    data = result.model_dump(mode="json")
    for key in ("id", "created_at", "processing_time_ms", "timings_ms"):
        data.pop(key)
    return json.dumps(data, sort_keys=True)


def _openmp_threads() -> set[int]:
    return {int(info["num_threads"]) for info in threadpool_info() if info["user_api"] == "openmp"}


def test_limit_applies_inside_the_context_and_is_restored(client: TestClient) -> None:
    before = _openmp_threads()
    assert before, "scikit-learn's OpenMP runtime should be loaded with the model"
    with inference_thread_limit(1):
        assert _openmp_threads() == {1}
    assert _openmp_threads() == before
    with inference_thread_limit(0):  # 0 keeps the library default
        assert _openmp_threads() == before


def test_outputs_identical_with_and_without_the_limit(client: TestClient) -> None:
    served: Analyzer = client.app.state.services.analyzer  # type: ignore[attr-defined]
    assert served.inference_threads == 1  # the default setting reaches the analyzer
    unlimited = dataclasses.replace(served, inference_threads=0)
    assert len(SAMPLES) >= 9
    for path in SAMPLES:
        data = path.read_bytes()
        limited = served.analyze(data, path.name)
        assert limited.timings_ms["inference"] > 0 and "sensitivity" in limited.timings_ms
        assert _without_run_details(limited) == _without_run_details(unlimited.analyze(data, path.name)), path.name


def test_setting_is_validated() -> None:
    assert Settings(_env_file=None).inference_threads == 1
    with pytest.raises(ValidationError):
        Settings(_env_file=None, inference_threads=-1)
