"""Regional measurement maps in the analysis result: present, consistent, separate from the model outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml.features import FEATURE_SCHEMA_VERSION
from ml.features.schema import schema_fingerprint
from ml.reference.regional import RULES
from ml.regional.maps import GRID, MAP_NAMES
from pixeliq.core.errors import ModelLoadError
from pixeliq.db.models import Analysis
from pixeliq.main import create_app
from pixeliq.ml.regional import load_regional_reference
from pixeliq.services.analysis import Analyzer

from .conftest import REGIONAL_REFERENCE_PATH, make_settings
from .images import encode, scene


def _analyse(client: TestClient, data: bytes) -> dict[str, Any]:
    response = client.post("/api/v1/analyze", files={"file": ("a.png", data, "image/png")})
    assert response.status_code == 201, response.text
    body: dict[str, Any] = response.json()
    return body


def test_result_has_regional_maps_and_consistent_flags(client: TestClient) -> None:
    image = scene(seed=2)
    image[192:384, 256:512] = 0  # one tile (row 1, col 1) pure black
    body = _analyse(client, encode(image))
    regions = body["regions"]
    assert regions["source"] == "measurement" and regions["grid"] == GRID
    assert (regions["analysis_width"], regions["analysis_height"]) == (1024, 768)
    assert len(regions["tiles"]) == GRID * GRID and regions["tiles"][5] == [256, 192, 512, 384]
    assert [m["name"] for m in regions["maps"]] == list(MAP_NAMES)
    assert all(len(m["values"]) == GRID * GRID for m in regions["maps"])
    assert [r["name"] for r in regions["rules"]] == [rule.name for rule in RULES]
    maps = {m["name"]: m["values"] for m in regions["maps"]}
    rules = {r["name"]: r for r in regions["rules"]}
    for flag in regions["flags"]:  # every flag is a tile strictly beyond its rule's threshold
        rule = rules[flag["rule"]]
        assert flag["value"] == maps[rule["map"]][flag["tile"]] and flag["threshold"] == rule["threshold"]
        beyond = flag["value"] < rule["threshold"] if rule["direction"] == "low" else flag["value"] > rule["threshold"]
        assert beyond
        assert flag["tile"] == flag["row"] * GRID + flag["col"]
    assert {(f["rule"], f["tile"]) for f in regions["flags"]} >= {("dark_region", 5), ("crushed_shadows", 5)}
    features = {f["name"]: f["value"] for f in body["features"]}
    assert min(maps["brightness"]) == features["region_lum_tile_min"]
    assert max(maps["shadow_clip"]) == features["region_shadow_clip_tile_max"]
    assert "regional" in body["timings_ms"]
    assert any("not a detected defect" in note for note in regions["notes"])


def test_regional_maps_do_not_change_the_model_outputs(client: TestClient) -> None:
    analyzer: Analyzer = client.app.state.services.analyzer  # type: ignore[attr-defined]
    data = encode(scene(seed=3))
    with_maps = analyzer.analyze(data, "a.png")
    without = Analyzer(release=analyzer.release, reference=analyzer.reference,
                       preprocessing=analyzer.preprocessing).analyze(data, "a.png")
    assert without.regions is None and with_maps.regions is not None
    assert with_maps.defects == without.defects and with_maps.quality == without.quality
    assert with_maps.features == without.features and with_maps.reliability == without.reliability


def test_regional_failure_returns_the_analysis_without_maps(client: TestClient,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    analyzer: Analyzer = client.app.state.services.analyzer  # type: ignore[attr-defined]
    assert analyzer.regional is not None

    def fail(*_: Any) -> Any:
        raise FloatingPointError("simulated")

    monkeypatch.setattr(type(analyzer.regional), "analyse", fail)
    body = _analyse(client, encode(scene(256, 256, seed=1)))
    assert body["regions"] is None and len(body["defects"]) == 6


def test_results_stored_without_regions_still_load(client: TestClient) -> None:
    posted = _analyse(client, encode(scene(256, 256, seed=4)))
    database = client.app.state.services.database  # type: ignore[attr-defined]
    with database.sessions.begin() as session:  # rewrite the row as an earlier version stored it
        row = session.get_one(Analysis, posted["id"])
        payload = json.loads(row.result_json)
        del payload["regions"]
        row.result_json = json.dumps(payload)
    stored = client.get(f"/api/v1/analyses/{posted['id']}")
    assert stored.status_code == 200 and stored.json()["regions"] is None
    assert stored.json()["defects"] == posted["defects"]


@pytest.mark.parametrize(("field", "value"), [("reference_format_version", "9.9"), ("grid", 8),
                                              ("feature_fingerprint", "something-else")])
def test_mismatched_regional_reference_refuses_startup(tmp_path: Path, field: str, value: Any) -> None:
    raw = json.loads(REGIONAL_REFERENCE_PATH.read_text("utf-8"))
    raw[field] = value
    path = tmp_path / "regional.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ModelLoadError):
        load_regional_reference(path, schema_fingerprint())
    with pytest.raises(ModelLoadError), TestClient(create_app(make_settings(tmp_path, regional_reference_path=path))):
        pass


def test_regional_rule_mismatch_and_missing_file_refuse_startup(tmp_path: Path) -> None:
    raw = json.loads(REGIONAL_REFERENCE_PATH.read_text("utf-8"))
    raw["rules"]["dark_region"]["direction"] = "high"
    path = tmp_path / "regional.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ModelLoadError, match="dark_region"):
        load_regional_reference(path, schema_fingerprint())
    del raw["rules"]["noisy_region"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ModelLoadError, match="malformed"):
        load_regional_reference(path, schema_fingerprint())
    with pytest.raises(ModelLoadError, match="build it"):
        load_regional_reference(tmp_path / "absent.json", schema_fingerprint())


def test_reference_rates_are_reported_as_built() -> None:
    raw = json.loads(REGIONAL_REFERENCE_PATH.read_text("utf-8"))
    reference = load_regional_reference(REGIONAL_REFERENCE_PATH, schema_fingerprint())
    assert raw["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert reference.train_clean_any_flag_rate == raw["train_clean_any_flag_rate"]
    assert reference.clean_validation_flag_rates["any"] == raw["validation_flag_rates"]["clean"]["any"]
    assert all(np.isfinite(v) for v in reference.thresholds.values())
