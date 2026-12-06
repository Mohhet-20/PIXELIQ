"""Per-image sensitivity of the presence heads: computed by the frozen model, consistent, non-invasive."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml.features import FEATURE_NAMES
from pixeliq.db.models import Analysis
from pixeliq.services.analysis import Analyzer
from pixeliq.services.sensitivity import SENSITIVITY_NOTE, presence_sensitivity

from .images import encode, scene

SAMPLES = Path(__file__).resolve().parents[2] / "samples" / "images"


def _analyse(client: TestClient, data: bytes, name: str = "a.png") -> dict[str, Any]:
    response = client.post("/api/v1/analyze", files={"file": (name, data, "image/png")})
    assert response.status_code == 201, response.text
    body: dict[str, Any] = response.json()
    return body


def _analyzer(client: TestClient) -> Analyzer:
    analyzer: Analyzer = client.app.state.services.analyzer  # type: ignore[attr-defined]
    return analyzer


def test_every_defect_has_a_consistent_sensitivity(client: TestClient) -> None:
    body = _analyse(client, encode(scene(seed=6)))
    for defect in body["defects"]:
        sensitivity = defect["sensitivity"]
        assert sensitivity["source"] == "ml_model" and sensitivity["note"] == SENSITIVITY_NOTE
        evidence = [item["feature"] for item in defect["evidence"]]
        assert [change["features"] for change in sensitivity["single"]] == [[name] for name in evidence]
        assert (sensitivity["combined"] is None) == (len(evidence) <= 1)
        changes = sensitivity["single"] + ([sensitivity["combined"]] if sensitivity["combined"] else [])
        for change in changes:
            assert change["probability"] - defect["presence"]["probability"] == pytest.approx(change["change"])
            assert change["detected"] == (change["probability"] >= defect["presence"]["threshold"])
            assert 0.0 <= change["probability"] <= 1.0
        if sensitivity["combined"]:
            assert sensitivity["combined"]["features"] == evidence
    assert "sensitivity" in body["timings_ms"]


def test_perturbations_match_an_independent_model_call(client: TestClient) -> None:
    analyzer = _analyzer(client)
    body = _analyse(client, encode(scene(seed=7)))
    vector = np.array([{f["name"]: f["value"] for f in body["features"]}[name] for name in FEATURE_NAMES])
    bundle = analyzer.release.bundle
    for j, defect in enumerate(body["defects"]):
        for change in defect["sensitivity"]["single"]:
            modified = vector.copy()
            modified[FEATURE_NAMES.index(change["features"][0])] = change["reference_values"][0]
            expected = bundle.predict(modified[None, :]).defect_probabilities[0, j]
            assert change["probability"] == pytest.approx(float(expected), abs=1e-12)


def test_a_feature_already_at_its_reference_value_has_no_effect(client: TestClient) -> None:
    analyzer = _analyzer(client)
    evidence = analyzer.reference.evidence
    vector = np.array([analyzer.reference.range_of(name)["median"] for name in FEATURE_NAMES])
    first = evidence["blur"]["features"][0]
    vector[FEATURE_NAMES.index(first["name"])] = first["train_without_defect"]["p50"]
    result = presence_sensitivity(analyzer.release.bundle, vector, evidence)["blur"]
    assert result.single[0].probability == pytest.approx(result.baseline_probability, abs=1e-12)


def test_blur_evidence_moves_a_blurred_sample_towards_absent(client: TestClient) -> None:
    body = _analyse(client, (SAMPLES / "02_blur.png").read_bytes(), "02_blur.png")
    blur = next(d for d in body["defects"] if d["type"] == "blur")
    assert blur["presence"]["detected"]  # the sample is a detected blur (samples/predictions.md)
    assert blur["sensitivity"]["combined"]["change"] < 0  # typical no-blur measurements lower the probability


def test_sensitivity_does_not_change_the_predictions(client: TestClient) -> None:
    analyzer = _analyzer(client)
    data = encode(scene(seed=8))
    result = analyzer.analyze(data, "a.png")
    direct = analyzer.release.bundle.predict(np.array([f.value for f in result.features])[None, :])
    for j, defect in enumerate(result.defects):
        assert defect.presence.probability == float(direct.defect_probabilities[0, j])
        assert defect.severity.level == int(direct.severity[0, j])


def test_results_stored_without_sensitivity_still_load(client: TestClient) -> None:
    posted = _analyse(client, encode(scene(256, 256, seed=4)))
    database = client.app.state.services.database  # type: ignore[attr-defined]
    with database.sessions.begin() as session:
        row = session.get_one(Analysis, posted["id"])
        payload = json.loads(row.result_json)
        for defect in payload["defects"]:
            del defect["sensitivity"]
        row.result_json = json.dumps(payload)
    stored = client.get(f"/api/v1/analyses/{posted['id']}").json()
    assert all(defect["sensitivity"] is None for defect in stored["defects"])
