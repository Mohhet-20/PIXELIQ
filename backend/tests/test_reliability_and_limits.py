"""The out-of-distribution reference (loading, binding to the release, the count rule) and the analysis gate."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml.features import FEATURE_NAMES
from pixeliq.core.errors import ModelLoadError, ServiceBusyError
from pixeliq.main import create_app
from pixeliq.ml.registry import load_release
from pixeliq.ml.reliability import load_reference
from pixeliq.services.limits import AnalysisGate

from .conftest import REFERENCE_PATH, RELEASE_DIR, make_settings

METADATA = {"width": 1024, "height": 768, "analysis_scale": 1.0, "grayscale_content": False, "has_alpha": False,
            "alpha_transparent_fraction": 0.0, "n_frames": 1, "format": "PNG"}


@pytest.fixture(scope="module")
def reference() -> Any:
    return load_reference(REFERENCE_PATH, load_release(RELEASE_DIR))


def test_reference_is_bound_to_the_release(reference: Any) -> None:
    raw = json.loads(REFERENCE_PATH.read_text("utf-8"))
    release = load_release(RELEASE_DIR)
    assert raw["model_sha256"] == release.model_sha256 and raw["feature_fingerprint"] == release.feature_fingerprint
    assert raw["dataset"]["splits_read"] == ["train", "validation"]
    assert reference.k == raw["ood_rule"]["k"] and reference.validation_flag_rate <= 0.01


def test_count_rule(reference: Any) -> None:
    medians = np.array([reference.range_of(name)["median"] for name in FEATURE_NAMES])
    assert reference.assess(medians, METADATA).status == "supported"
    shifted = medians.copy()
    shifted[: reference.k - 1] = reference.high[: reference.k - 1] + 1.0
    almost = reference.assess(shifted, METADATA)
    assert almost.status == "supported" and len(almost.outside_features) == reference.k - 1
    shifted[reference.k - 1] = reference.low[reference.k - 1] - 1.0
    flagged = reference.assess(shifted, METADATA)
    assert flagged.status == "out_of_distribution" and flagged.outside_features[-1].direction == "below"


@pytest.mark.parametrize(("change", "code", "status"), [
    ({"width": 600, "height": 400}, "below_training_resolution", "limited"),
    ({"width": 1024, "height": 300}, "aspect_ratio_outside_training", "limited"),
    ({"has_alpha": True, "alpha_transparent_fraction": 0.2}, "transparency", "limited"),
    ({"n_frames": 3}, "multiple_frames", "limited"),
    ({"format": "WEBP"}, "webp_compression", "supported"),
    ({"width": 4000, "height": 3000, "analysis_scale": 0.256}, "downscaled_for_analysis", "supported"),
])
def test_input_conditions(reference: Any, change: dict[str, Any], code: str, status: str) -> None:
    medians = np.array([reference.range_of(name)["median"] for name in FEATURE_NAMES])
    result = reference.assess(medians, {**METADATA, **change})
    assert code in [c.code for c in result.conditions] and result.status == status


@pytest.mark.parametrize("field", ["model_sha256", "feature_fingerprint", "reference_format_version"])
def test_mismatched_reference_refuses_startup(tmp_path: Path, field: str) -> None:
    raw = json.loads(REFERENCE_PATH.read_text("utf-8"))
    raw[field] = "something-else"
    path = tmp_path / "reference.json"
    path.write_bytes(json.dumps(raw).encode("utf-8"))
    with pytest.raises(ModelLoadError):
        load_reference(path, load_release(RELEASE_DIR))
    with pytest.raises(ModelLoadError), TestClient(create_app(make_settings(tmp_path, reference_path=path))):
        pass


def test_missing_reference_refuses_startup(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="build it"):
        load_reference(tmp_path / "absent.json", load_release(RELEASE_DIR))


def test_gate_bounds_concurrency_and_waiting() -> None:
    gate = AnalysisGate(max_concurrent=1, max_waiting=1, timeout_seconds=0.2)
    entered, release = threading.Event(), threading.Event()

    def hold() -> None:
        with gate.slot():
            entered.set()
            release.wait(5)

    holder = threading.Thread(target=hold)
    holder.start()
    entered.wait(5)
    with pytest.raises(ServiceBusyError, match="Timed out"), gate.slot():  # waits, then times out
        pass
    waiter_started = threading.Event()

    def wait_for_slot() -> None:
        waiter_started.set()
        try:
            with gate.slot():
                pass
        except ServiceBusyError:
            pass

    waiter = threading.Thread(target=wait_for_slot)
    waiter.start()
    waiter_started.wait(5)
    while gate.admitted < 2:  # the waiter occupies the only waiting place
        threading.Event().wait(0.01)
    with pytest.raises(ServiceBusyError, match="busy"), gate.slot():  # no waiting place left: refused at once
        pass
    release.set()
    holder.join(5)
    waiter.join(5)
    assert gate.admitted == 0
