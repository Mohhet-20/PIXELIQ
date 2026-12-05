"""Schema stability, finiteness on edge-case images, determinism and the feature table format."""

from __future__ import annotations

import io
import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from ml.data_engineering import image_validator
from ml.data_engineering.fileio import write_json
from ml.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    FEATURE_SPECS,
    context,
    extract_features_from_array,
    extract_features_from_bytes,
    feature_schema,
    schema_fingerprint,
)
from ml.features.schema import FAMILIES, SchemaError, runtime_versions, validate_features
from ml.features.spec import FRACTION
from ml.features.table import SCHEMA_SIDECAR, read_feature_table, write_feature_table

from .conftest import synthetic_image

# Changing any feature name, order, unit, description, processing-contract rule or the analysis resolution
# changes this value.
# Update it only together with FEATURE_SCHEMA_VERSION (see the versioning rules in ml/features/schema.py).
PINNED_FINGERPRINT = "4954989d7cd119f98bcc97225db1578d7b57703289958afe0629d945cbcf1119"


def _edge_cases() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:200, 0:300]
    return {
        "black": np.zeros((200, 300, 3), np.uint8),
        "white": np.full((200, 300, 3), 255, np.uint8),
        "mid_grey": np.full((200, 300, 3), 128, np.uint8),
        "minimum_size": synthetic_image(2, height=64, width=64),
        "single_colour": np.broadcast_to(np.array([200, 30, 90], np.uint8), (128, 128, 3)).copy(),
        "uniform_noise": rng.integers(0, 256, (200, 300, 3), dtype=np.uint8),
        "checkerboard": (((yy // 1 + xx // 1) % 2) * 255).astype(np.uint8),
        "vertical_ramp": np.repeat(np.linspace(0, 255, 200)[:, None], 300, axis=1).astype(np.uint8),
        "extreme_aspect": synthetic_image(4, height=64, width=1280),
    }


def test_schema_is_complete_ordered_and_pinned() -> None:
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == len(FEATURE_SPECS) == 60
    assert FEATURE_SCHEMA_VERSION == "1.0.0"
    assert schema_fingerprint() == PINNED_FINGERPRINT
    assert schema_fingerprint(512) != PINNED_FINGERPRINT  # analysis resolution is part of the definition
    document = feature_schema()
    assert [f["name"] for f in document["features"]] == list(FEATURE_NAMES)
    assert [f["index"] for f in document["features"]] == list(range(60))
    assert {spec.family for spec in FEATURE_SPECS} == set(FAMILIES)
    assert all(spec.unit and spec.description for spec in FEATURE_SPECS)


def test_result_follows_schema_order(rgb_image: np.ndarray) -> None:
    result = extract_features_from_array(rgb_image)
    assert result.ok and result.features is not None
    assert tuple(result.features) == FEATURE_NAMES
    vector = result.vector()
    assert vector.dtype == np.float64 and vector.shape == (60,)
    assert vector.tolist() == list(result.features.values())


@pytest.mark.parametrize("name", list(_edge_cases()))
def test_edge_cases_give_complete_finite_vectors(name: str) -> None:
    result = extract_features_from_array(_edge_cases()[name])
    assert result.ok, result.error
    assert result.features is not None
    validate_features(result.features)
    for spec in FEATURE_SPECS:
        value = result.features[spec.name]
        assert math.isfinite(value), spec.name
        assert not (value == 0.0 and math.copysign(1.0, value) < 0), f"{spec.name} is -0.0"
        if spec.unit == FRACTION:
            assert 0.0 <= value <= 1.0, spec.name


def test_constant_images_measure_exactly_zero_detail() -> None:
    for name in ("black", "white", "mid_grey", "single_colour"):
        features = extract_features_from_array(_edge_cases()[name]).features
        assert features is not None
        for key in ("sharp_laplacian_var", "sharp_hf_energy_ratio", "contrast_rms", "contrast_local_mean",
                    "noise_sigma_global", "noise_mad_residual", "hist_entropy", "hist_skewness"):
            assert features[key] == 0.0, (name, key)
        assert features["compression_blockiness_mean"] == 1.0
    grey = extract_features_from_array(_edge_cases()["mid_grey"]).features
    assert grey is not None and grey["lum_mean"] == 128.0 and grey["lum_p01"] == 128.0


def test_extraction_is_deterministic(rgb_image: np.ndarray) -> None:
    buffer = io.BytesIO()
    Image.fromarray(rgb_image).save(buffer, format="PNG")
    first = extract_features_from_bytes(buffer.getvalue())
    second = extract_features_from_bytes(buffer.getvalue())
    third = extract_features_from_array(rgb_image.copy())
    assert first.features == second.features == third.features
    assert first.metadata is not None and second.metadata is not None
    assert first.metadata == second.metadata


def test_metadata_is_separate_from_features(rgb_image: np.ndarray) -> None:
    result = extract_features_from_array(rgb_image)
    assert result.metadata is not None and result.features is not None
    assert not set(result.metadata) & set(result.features)
    assert result.metadata["schema_version"] == FEATURE_SCHEMA_VERSION
    assert result.metadata["schema_fingerprint"] == PINNED_FINGERPRINT
    assert {"preprocess", "total", "sharpness", "color"} <= set(result.timings_ms)


def test_validate_features_rejects_bad_mappings() -> None:
    good = dict.fromkeys(FEATURE_NAMES, 0.0)
    validate_features(good)
    with pytest.raises(SchemaError, match="missing"):
        validate_features({k: v for k, v in good.items() if k != "lum_mean"})
    with pytest.raises(SchemaError, match="order"):
        validate_features(dict(reversed(list(good.items()))))
    with pytest.raises(SchemaError, match="non-finite"):
        validate_features({**good, "lum_mean": float("nan")})
    with pytest.raises(SchemaError, match="non-finite"):
        validate_features({**good, "lum_mean": float("inf")})


def _write_sidecar(directory: Path, runtime: dict[str, str] | None = None) -> None:
    write_json(directory / SCHEMA_SIDECAR, {**feature_schema(), "schema_fingerprint": schema_fingerprint(),
                                            "runtime": runtime or runtime_versions()})


def test_feature_table_round_trips_exactly(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    rows = [(f"s{i}", rng.normal(size=60).tolist()) for i in range(3)]
    path = tmp_path / "features.csv"
    assert write_feature_table(path, rows) == 3
    _write_sidecar(tmp_path)
    ids, matrix = read_feature_table(path)
    assert ids == ["s0", "s1", "s2"]
    assert matrix.tolist() == [values for _, values in rows]
    assert b"\r\n" not in path.read_bytes()


def test_feature_table_refuses_invalid_rows_and_foreign_schemas(tmp_path: Path) -> None:
    path = tmp_path / "features.csv"
    with pytest.raises(SchemaError):
        write_feature_table(path, [("bad", [float("nan")] * 60)])
    with pytest.raises(SchemaError):
        write_feature_table(path, [("short", [0.0] * 59)])
    write_feature_table(path, [("s0", [0.0] * 60)])
    with pytest.raises(SchemaError, match="not found"):
        read_feature_table(path)
    write_json(tmp_path / SCHEMA_SIDECAR, {"analysis_long_side": 1024, "schema_fingerprint": "0" * 64})
    with pytest.raises(SchemaError, match="different feature schema"):
        read_feature_table(path)
    _write_sidecar(tmp_path)
    path.write_text("sample_id,lum_mean\ns0,1.0\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="header"):
        read_feature_table(path)


@pytest.mark.parametrize("module,name,value", [
    (image_validator, "ALPHA_BACKGROUND", (0, 0, 0)),
    (image_validator, "SIXTEEN_BIT_PEAK", 65536.0),
    (context, "RESIZE_INTERPOLATION", cv2.INTER_LINEAR),
    (context, "BORDER_MODE", cv2.BORDER_REFLECT_101),
    (context, "NATIVE_CROP", 1024),
    (context, "BT601", (0.2126, 0.7152, 0.0722)),
    (context, "REC709", (0.299, 0.587, 0.114)),
    (context, "PERCENTILE_METHOD", "nearest"),
    (context, "SOBEL_SCALE", 1.0),
])
def test_processing_contract_changes_change_the_fingerprint(monkeypatch: pytest.MonkeyPatch, module: Any, name: str,
                                                             value: object) -> None:
    monkeypatch.setattr(module, name, value)
    assert schema_fingerprint() != PINNED_FINGERPRINT


def test_processing_contract_is_recorded_and_runtime_is_not_fingerprinted() -> None:
    contract = feature_schema()["processing"]
    assert contract["alpha"]["background_rgb"] == [255, 255, 255]
    assert contract["analysis_image"]["interpolation"] == {"name": "INTER_AREA", "value": cv2.INTER_AREA}
    assert contract["border"]["mode"]["name"] == "BORDER_REFLECT"
    assert contract["percentile_method"] == "linear"
    assert "runtime" not in feature_schema()
    assert set(runtime_versions()) == {"python", "numpy", "opencv", "pillow"}


def test_runtime_version_mismatch_warns_but_reads(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "features.csv"
    write_feature_table(path, [("s0", [0.0] * 60)])
    _write_sidecar(tmp_path, runtime={**runtime_versions(), "opencv": "0.0.0"})
    with caplog.at_level(logging.WARNING, logger="ml.features.table"):
        ids, _ = read_feature_table(path)
    assert ids == ["s0"] and "written with libraries" in caplog.text
