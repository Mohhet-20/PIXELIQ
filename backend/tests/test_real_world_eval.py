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


# ---- extended sheets, majority vote, intervals, groups, uncertainty and localisation (made-up labels) ----


def _write_v2(path: Path, script: ModuleType, annotator: str, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=script.COLUMNS_V2)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: "" for c in script.COLUMNS_V2} | {
                "annotator": annotator, "source": "test", "licence": "generated", "exclude": "no",
                "overall_quality": "ACCEPTABLE", "group": "phone", **{d: "none" for d in script.DEFECTS}, **row})
    return path


def test_extended_columns_are_validated(script: ModuleType, tmp_path: Path) -> None:
    good = _write_v2(tmp_path / "good.csv", script, "C", [
        {"image_file": "img0.png", "blur": "moderate", "uncertain": "blur;overall_quality",
         "localized_defect": "blur", "localized_tiles": "5;6", "group": "web"}])
    annotation = script.read_annotations(good)["img0.png"]
    assert annotation.group == "web" and annotation.uncertain == {"blur", "overall_quality"}
    assert (annotation.localized_defect, annotation.localized_tiles) == ("blur", (5, 6))
    cases = {
        "group must be empty or one of": {"group": "tablet"},
        "uncertain may only list": {"uncertain": "colour"},
        "localized_tiles must be tile numbers": {"localized_defect": "blur", "blur": "mild",
                                                 "localized_tiles": "16"},
        "needs localized_tiles": {"localized_defect": "blur", "blur": "mild"},
        "is labelled none": {"localized_defect": "noise", "localized_tiles": "1"},
        "without localized_defect": {"localized_tiles": "1"},
    }
    for message, row in cases.items():
        bad = _write_v2(tmp_path / "bad.csv", script, "C", [{"image_file": "img0.png", **row}])
        with pytest.raises(script.AnnotationError, match=message):
            script.read_annotations(bad)


def test_majority_helpers_and_intervals(script: ModuleType) -> None:
    assert script.majority([True, True, False]) is True
    assert script.majority([True, False]) is None  # two annotators: both must agree
    assert script.majority(["A", "B", "C"]) is None and script.majority([]) is None
    low, high = script.wilson(8, 10)
    assert low < 0.8 < high and low >= 0.0 and high <= 1.0
    assert script.wilson(0, 0) is None and script.wilson(0, 5)[0] == 0.0
    assert script.bootstrap(lambda idx: 1.0, 1) is None
    assert script.bootstrap(lambda idx: float(len(idx)), 10) == [10.0, 10.0]


def test_three_annotators_majority_metrics_groups_and_localisation(script: ModuleType, tmp_path: Path,
                                                                    client: TestClient) -> None:
    analyzer = client.app.state.services.analyzer  # type: ignore[attr-defined]
    images = _images(tmp_path / "images")
    common = {"img1.png": {"group": "web"}, "img2.png": {"group": "camera"}}
    sheets = []
    for code, blur in (("A", "mild"), ("B", "moderate"), ("C", "none")):
        sheets.append(_write_v2(tmp_path / f"{code}.csv", script, code, [
            {"image_file": "img0.png", "blur": blur, "uncertain": "blur" if code == "C" else "",
             **({"localized_defect": "blur", "localized_tiles": "0;1"} if blur != "none" else {})},
            {"image_file": "img1.png", **common["img1.png"],
             "overall_quality": "DEGRADED" if code != "C" else "DEFECTIVE"},
            {"image_file": "img2.png", **common["img2.png"]}]))
    result: dict[str, Any] = script.evaluate(images, sheets, analyzer)
    assert result["annotators"] == 3 and result["aggregation"].startswith("strict majority")
    blur = result["defects"]["blur"]
    assert (blur["n"], blur["positives"], blur["annotators_disagree"]) == (3, 1, 0)  # 2 of 3 say blurred
    assert set(blur) >= {"precision_ci", "recall_ci", "f1_ci", "reliability"}
    assert sum(b["n"] for b in blur["reliability"]) == 3
    quality = result["quality"]
    assert quality["n"] == 3 and sum(map(sum, quality["confusion_matrix"]["counts"])) == 3
    assert [sum(row) for row in quality["confusion_matrix"]["counts"]] == [2, 1, 0]  # truth: 2 acceptable, 1 degraded
    assert set(result["by_group"]) == {"phone", "web", "camera"}
    assert result["confident_subset"]["defects"]["blur"]["marked_uncertain"] == 1
    assert result["confident_subset"]["defects"]["blur"]["n"] == 2
    localisation = result["localisation"]["blur"]
    assert localisation["n"] == 1 and localisation["chance"] == 2 / 16
    assert localisation["images"][0]["tiles"] == [0, 1]
    assert result["annotator_agreement"]["blur"]["presence_kappa"] is not None
    text = script.report(result)
    for heading in ("Annotated \\ predicted", "## By image group", "## Labels no annotator marked as uncertain",
                    "## Localized defects"):
        assert heading in text


def test_consensus_is_the_strict_majority_and_never_overwrites(script: ModuleType, tmp_path: Path) -> None:
    images = _images(tmp_path / "images")
    a = _write_v2(tmp_path / "a.csv", script, "A", [{"image_file": f"img{i}.png", "noise": "mild"}
                                                     for i in range(3)])
    b = _write_v2(tmp_path / "b.csv", script, "B", [{"image_file": f"img{i}.png", "noise": "mild" if i else "none"}
                                                     for i in range(3)])
    output = tmp_path / "consensus.csv"
    assert script.main(["--images", str(images), "--annotations", str(a), "--annotations", str(b),
                        "--consensus", str(output)]) == 0
    with output.open(encoding="utf-8", newline="") as handle:
        rows = {r["image_file"]: r for r in csv.DictReader(handle)}
    assert rows["img0.png"]["noise"] == "" and rows["img1.png"]["noise"] == "mild"  # disagreement stays empty
    assert rows["img1.png"]["annotator"] == "majority-of-2" and rows["img1.png"]["blur"] == "none"
    before = output.read_bytes()
    assert script.main(["--images", str(images), "--annotations", str(a), "--annotations", str(b),
                        "--consensus", str(output)]) == 2
    assert output.read_bytes() == before


def test_sheets_must_come_from_different_annotators(script: ModuleType, tmp_path: Path) -> None:
    images = _images(tmp_path / "images")
    a = _write_v2(tmp_path / "a.csv", script, "A", [{"image_file": f"img{i}.png"} for i in range(3)])
    again = _write_v2(tmp_path / "again.csv", script, "A", [{"image_file": f"img{i}.png"} for i in range(3)])
    with pytest.raises(script.AnnotationError, match="more than one sheet"):
        script.check_annotations(images, [a, again])
    many = [_write_v2(tmp_path / f"s{k}.csv", script, f"P{k}", [{"image_file": f"img{i}.png"} for i in range(3)])
            for k in range(6)]
    with pytest.raises(script.AnnotationError, match="one to 5 annotation files"):
        script.check_annotations(images, many)
