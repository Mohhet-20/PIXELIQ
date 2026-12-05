from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.data_engineering.config import OPERATIONS
from ml.data_engineering.fileio import read_json, read_jsonl, write_json
from ml.data_engineering.generation import (
    GenerationError,
    derive_seed,
    plan_variant,
    run_generation,
    variant_layout,
)
from ml.data_engineering.labeling import severity_from_value
from ml.data_engineering.source_loader import discover_sources, prepare_sources
from ml.scripts import generate_degradations, prepare_dataset

from .conftest import TEST_CLI_ARGS, make_source_dir, synthetic_image, write_png


def test_derived_seeds_are_stable_and_distinct() -> None:
    assert derive_seed(1, "src_a", 0) == derive_seed(1, "src_a", 0)
    seeds = {derive_seed(1, f"src_{i}", v) for i in range(50) for v in range(11)}
    assert len(seeds) == 550
    assert derive_seed(1, "src_a", 0) != derive_seed(2, "src_a", 0)


def test_layout_matches_config(config: dict[str, Any]) -> None:
    kinds = [kind for kind, _ in variant_layout(config)]
    assert kinds == ["clean", "benign", *["single"] * 5, "corruption", "pair", "pair", "compound"]


@pytest.mark.parametrize("kind,defect", [("benign", None), ("single", "blur"), ("single", "underexposure"),
                                         ("single", "overexposure"), ("single", "noise"),
                                         ("single", "compression"), ("pair", None), ("compound", None)])
def test_planned_parameters_always_fall_inside_a_band(config: dict[str, Any], kind: str, defect: str | None) -> None:
    for seed in range(300):
        for op in plan_variant(kind, defect, np.random.default_rng(seed), config):
            if op["defect"] is None:
                continue
            band = config["bands"][OPERATIONS[op["op"]][1]]
            assert severity_from_value(float(op["params"][band["param"]]), band) == op["severity"]
            if kind == "benign":
                assert op["severity"] == 0
            else:
                assert op["severity"] >= 1


def test_compound_and_pair_never_mix_exposure_directions(config: dict[str, Any]) -> None:
    for seed in range(300):
        for kind in ("pair", "compound"):
            defects = {op["defect"] for op in plan_variant(kind, None, np.random.default_rng(seed), config)}
            assert not {"underexposure", "overexposure"} <= defects
            assert "corruption" not in defects


def test_generation_is_byte_reproducible(tmp_path: Path) -> None:
    source_dir = make_source_dir(tmp_path / "sources", 5)
    manifests = []
    for name in ("a", "b"):
        root = tmp_path / name
        assert prepare_dataset.main(["--source", f"s={source_dir}", "--dataset-root", str(root), *TEST_CLI_ARGS]) == 0
        assert generate_degradations.main(["--dataset-root", str(root), "--workers", "2" if name == "b" else "1"]) == 0
        manifests.append((root / "manifests" / "samples.jsonl").read_bytes())
        assert (root / "manifests" / "sources.jsonl").read_bytes() == \
            (tmp_path / "a" / "manifests" / "sources.jsonl").read_bytes()
    assert manifests[0] == manifests[1]


def test_rerun_reuses_existing_samples(built_dataset: Path) -> None:
    before = (built_dataset / "manifests" / "samples.jsonl").read_bytes()
    assert generate_degradations.main(["--dataset-root", str(built_dataset), "--workers", "1"]) == 0
    state = read_json(built_dataset / "manifests" / "generation_state.json")
    assert state["samples_reused"] == state["samples_written"]
    assert (built_dataset / "manifests" / "samples.jsonl").read_bytes() == before


def test_deleted_sample_is_regenerated_identically(built_dataset: Path) -> None:
    record = read_jsonl(built_dataset / "manifests" / "samples.jsonl")[3]
    path = built_dataset / record["relative_path"]
    path.unlink()
    assert generate_degradations.main(["--dataset-root", str(built_dataset), "--workers", "1"]) == 0
    assert path.is_file()
    assert read_jsonl(built_dataset / "manifests" / "samples.jsonl")[3] == record


def test_changed_configuration_requires_force(built_dataset: Path) -> None:
    config_path = built_dataset / "manifests" / "pipeline_config.json"
    cfg = read_json(config_path)
    cfg["dataset"]["master_seed"] += 1
    write_json(config_path, cfg)
    with pytest.raises(GenerationError):
        run_generation(built_dataset, cfg, workers=1, log=lambda _: None)
    state = run_generation(built_dataset, cfg, workers=1, force=True, log=lambda _: None)
    assert state["samples_reused"] == 0 and state["samples_written"] > 0


def test_samples_carry_correct_labels(built_dataset: Path) -> None:
    samples = read_jsonl(built_dataset / "manifests" / "samples.jsonl")
    for record in samples:
        if record["variant_kind"] in ("clean", "benign"):
            assert record["overall_quality"] == "ACCEPTABLE" and record["defects_present"] == []
        if record["variant_kind"] == "corruption":
            assert record["labels"]["corruption"] >= 1 and record["overall_quality"] == "DEFECTIVE"
            op = record["operations"][0]
            assert op["label_basis"] == "measured_damaged_fraction" and "damaged_fraction" in op["measured"]
        if record["variant_kind"] == "single":
            assert len(record["defects_present"]) == 1


# --------------------------------------------------------------------------- source ingestion


def test_source_identity_comes_from_content_not_filename(tmp_path: Path, config: dict[str, Any]) -> None:
    first = make_source_dir(tmp_path / "a", 2, with_sidecar=False)
    second = tmp_path / "b"
    shutil.copytree(first, second)
    (second / "img_000.png").rename(second / "renamed.png")
    result_a = prepare_sources(discover_sources(first, "x"), config, tmp_path / "pa", tmp_path)
    result_b = prepare_sources(discover_sources(second, "x"), config, tmp_path / "pb", tmp_path)
    ids_a = {r["source_id"] for r in result_a.accepted}
    ids_b = {r["source_id"] for r in result_b.accepted}
    assert ids_a == ids_b and len(ids_a) == 2


def test_sidecar_provenance_and_default_licence(tmp_path: Path, config: dict[str, Any]) -> None:
    with_meta = make_source_dir(tmp_path / "a", 1)
    without_meta = make_source_dir(tmp_path / "b", 1, with_sidecar=False, start_seed=300)
    rec_a = prepare_sources(discover_sources(with_meta, "a"), config, tmp_path / "p", tmp_path).accepted[0]
    rec_b = prepare_sources(discover_sources(without_meta, "b"), config, tmp_path / "p", tmp_path).accepted[0]
    assert rec_a["license"] == "CC0" and rec_a["group_id"] == "group-pair" and rec_a["original_id"] == "test:0"
    assert rec_b["license"] == "unspecified" and rec_b["group_id"] == rec_b["source_id"]


def test_prepare_rejects_invalid_and_duplicate_sources(tmp_path: Path, config: dict[str, Any]) -> None:
    directory = make_source_dir(tmp_path / "src", 2, with_sidecar=False)
    (directory / "zz_copy.png").write_bytes((directory / "img_000.png").read_bytes())  # byte duplicate, sorts last
    image = synthetic_image(100, height=342, width=512)
    write_png(directory / "near.png", np.clip(image.astype(int) + 1, 0, 255).astype(np.uint8))  # near duplicate
    write_png(directory / "gray.png", np.repeat(image[:, :, :1], 3, axis=2))                # grayscale
    write_png(directory / "dark.png", (image // 6).astype(np.uint8))                        # too dark
    write_png(directory / "tiny.png", image[:40, :60])                                       # too small
    (directory / "broken.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)              # corrupt
    (directory / "notes.txt").write_text("ignored: not an image extension")
    result = prepare_sources(discover_sources(directory, "x"), config, tmp_path / "p", tmp_path)
    reasons = {r["file"]: r["reason"] for r in result.rejected}
    assert len(result.accepted) == 2
    assert reasons == {
        "broken.jpg": "decode_failed",
        "zz_copy.png": "duplicate_bytes",  # the first file in sorted order is kept
        "dark.png": "mean_luminance_out_of_range",
        "gray.png": "grayscale",
        "near.png": "near_duplicate",
        "tiny.png": "long_side_too_small",
    }


def test_missing_source_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_sources(tmp_path / "nope", "x")
