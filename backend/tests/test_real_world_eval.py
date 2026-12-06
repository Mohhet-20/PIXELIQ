"""Mechanics of the real-world evaluation script, on generated images with made-up annotations.

These tests check validation, agreement handling and metric arithmetic only. They are not an evaluation and
their numbers mean nothing about real-world accuracy.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from fastapi.testclient import TestClient

from .images import encode, scene

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("evaluate_real_world",
                                                  ROOT / "backend/scripts/evaluate_real_world.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while the class is created
    spec.loader.exec_module(module)
    return module


def _write(path: Path, script: ModuleType, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=script.COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({"annotator": "A", "source": "test", "licence": "generated", "exclude": "no",
                             "notes": "", "overall_quality": "ACCEPTABLE",
                             **{d: "none" for d in script.DEFECTS}, **row})
    return path


def _images(folder: Path) -> Path:
    folder.mkdir()
    for i in range(3):
        (folder / f"img{i}.png").write_bytes(encode(scene(256, 256, seed=i)))
    return folder


def test_template_matches_the_expected_columns(script: ModuleType) -> None:
    template = ROOT / "evaluation/real-world/annotations_template.csv"
    annotations = script.read_annotations(template)
    assert set(annotations) == {"example_001.jpg", "example_002.jpg"}
    assert annotations["example_002.jpg"].severity["blur"] == 2


def test_invalid_or_incomplete_annotations_are_refused(script: ModuleType, tmp_path: Path,
                                                       client: TestClient) -> None:
    analyzer = client.app.state.services.analyzer  # type: ignore[attr-defined]
    images = _images(tmp_path / "images")
    bad = _write(tmp_path / "bad.csv", script, [{"image_file": "img0.png", "blur": "very"}])
    with pytest.raises(script.AnnotationError, match="blur must be one of"):
        script.read_annotations(bad)
    partial = _write(tmp_path / "partial.csv", script, [{"image_file": "img0.png"}])
    with pytest.raises(script.AnnotationError, match="not annotated"):
        script.evaluate(images, [partial], analyzer)


def test_metrics_agreement_and_exclusions(script: ModuleType, tmp_path: Path, client: TestClient) -> None:
    analyzer = client.app.state.services.analyzer  # type: ignore[attr-defined]
    images = _images(tmp_path / "images")
    a = _write(tmp_path / "a.csv", script, [
        {"image_file": "img0.png", "blur": "mild"},
        {"image_file": "img1.png"},
        {"image_file": "img2.png", "exclude": "yes"}])
    b = _write(tmp_path / "b.csv", script, [
        {"image_file": "img0.png", "blur": "none", "annotator": "B"},
        {"image_file": "img1.png", "annotator": "B"},
        {"image_file": "img2.png", "annotator": "B"}])
    result: dict[str, Any] = script.evaluate(images, [a, b], analyzer)
    assert (result["n_images"], result["excluded"], result["analysed"]) == (3, 1, 2)
    assert result["defects"]["blur"]["annotators_disagree"] == 1 and result["defects"]["blur"]["n"] == 1
    assert result["defects"]["noise"]["n"] == 2 and result["defects"]["noise"]["positives"] == 0
    assert set(result["images"]) == {"img0.png", "img1.png", "img2.png"}
    assert "Real-world evaluation" in script.report(result)


def test_cohen_kappa(script: ModuleType) -> None:
    assert script.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert script.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
    assert script.cohen_kappa([], []) is None


def test_init_writes_blank_sheets_that_check_refuses_until_filled(script: ModuleType, tmp_path: Path) -> None:
    images = _images(tmp_path / "images")
    (images / "Thumbs.db").write_bytes(b"x")  # operating-system files are not images
    (images / ".hidden").write_bytes(b"x")
    paths = script.init_sheets(images, ["A", "B"], tmp_path)
    assert [p.name for p in paths] == ["annotations_A.csv", "annotations_B.csv"]
    with paths[0].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["image_file"] for r in rows] == ["img0.png", "img1.png", "img2.png"]
    assert all(r["annotator"] == "A" and r["blur"] == "" and r["overall_quality"] == "" for r in rows)
    with pytest.raises(script.AnnotationError, match="refusing to overwrite"):
        script.init_sheets(images, ["A"], tmp_path)
    with pytest.raises(script.AnnotationError, match="blur must be one of"):  # blank labels are never accepted
        script.check_annotations(images, paths)
    assert script.main(["--images", str(images), "--annotations", str(paths[0]), "--check"]) == 2

    filled = _write(tmp_path / "filled.csv", script, [{"image_file": f"img{i}.png"} for i in range(3)])
    sets, files, included = script.check_annotations(images, [filled])
    assert files == ["img0.png", "img1.png", "img2.png"] and included == files and len(sets) == 1
    assert script.main(["--images", str(images), "--annotations", str(filled), "--check"]) == 0


def test_init_refuses_bad_annotator_codes_and_empty_folders(script: ModuleType, tmp_path: Path) -> None:
    images = _images(tmp_path / "images")
    with pytest.raises(script.AnnotationError, match="annotator codes"):
        script.init_sheets(images, ["A", "A"], tmp_path)
    with pytest.raises(script.AnnotationError, match="annotator codes"):
        script.init_sheets(images, ["A", "B", "C"], tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(script.AnnotationError, match="no image files"):
        script.init_sheets(empty, ["A"], tmp_path)
    with pytest.raises(script.AnnotationError, match="no images folder"):
        script.image_files(tmp_path / "missing")


def test_ai_labels_are_reported_as_exploratory_never_as_human(script: ModuleType, tmp_path: Path,
                                                              client: TestClient) -> None:
    analyzer = client.app.state.services.analyzer  # type: ignore[attr-defined]
    images = _images(tmp_path / "images")
    ai = _write(tmp_path / "ai.csv", script, [{"image_file": f"img{i}.png", "annotator": "AI-model"}
                                              for i in range(3)])
    with pytest.raises(script.AnnotationError, match="mark AI-generated labels"):
        script.check_annotations(images, [ai])  # human is the default origin
    assert script.main(["--images", str(images), "--annotations", str(ai), "--check"]) == 2
    assert script.main(["--images", str(images), "--annotations", str(ai), "--check", "--label-origin", "ai"]) == 0
    human_results = ROOT / "evaluation/real-world/results"
    assert script.main(["--images", str(images), "--annotations", str(ai), "--label-origin", "ai",
                        "--output", str(human_results)]) == 2

    result: dict[str, Any] = script.evaluate(images, [ai], analyzer, "ai")
    assert result["label_origin"] == "ai" and result["human_validated"] is False
    text = script.report(result)
    assert text.startswith("# Exploratory evaluation with AI-generated labels (not a human real-world evaluation)")
    assert "not by human annotators" in text and "AI annotator(s)" in text

    human = _write(tmp_path / "human.csv", script, [{"image_file": f"img{i}.png"} for i in range(3)])
    human_result: dict[str, Any] = script.evaluate(images, [human], analyzer)
    assert human_result["label_origin"] == "human" and human_result["human_validated"] is True
    assert script.report(human_result).startswith("# Real-world evaluation") and "Exploratory" not in \
        script.report(human_result)
