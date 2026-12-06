"""The committed failure gallery: consistent with the release's recorded validation metrics, never the test split.

Regenerating it needs the local dataset (``backend/scripts/failure_gallery.py``); these checks need only the
committed files.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
GALLERY = ROOT / "ml" / "reports" / "failure_gallery"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("failure_gallery", ROOT / "backend/scripts/failure_gallery.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gallery() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(GALLERY.with_suffix(".json").read_text("utf-8"))
    return data


def test_gallery_is_the_release_on_validation_only(gallery: dict[str, Any]) -> None:
    metadata = json.loads((ROOT / "ml/artifacts/release/metadata.json").read_text("utf-8"))
    assert gallery["split"] == "validation" and gallery["test_split_used"] is False
    assert gallery["model_version"] == metadata["model_version"]
    assert gallery["n"] == metadata["dataset"]["validation"]["samples"]
    f1 = [2 * d["true_positives"] / (2 * d["true_positives"] + d["false_positives"] + d["false_negatives"])
          for d in gallery["defects"].values()]
    assert sum(f1) / len(f1) == pytest.approx(metadata["validation"]["defects"]["macro_f1"], abs=1e-9)


def test_counts_and_examples_are_consistent(gallery: dict[str, Any]) -> None:
    metadata = json.loads((ROOT / "ml/artifacts/release/metadata.json").read_text("utf-8"))
    for defect, d in gallery["defects"].items():
        assert d["positives"] == metadata["dataset"]["validation"]["defect_positives"][defect]
        assert d["true_positives"] + d["false_negatives"] == d["positives"]
        missed = sum(level["missed"] for level in d["missed_by_true_severity"].values())
        assert missed == d["false_negatives"]
        assert sum(d["false_positives_by_other_degradation"].values()) == d["false_positives"]
        examples = d["examples"]
        assert len(examples["false_positives"]) == min(5, d["false_positives"])
        assert len(examples["false_negatives"]) == min(5, d["false_negatives"])
        for entry in examples["false_positives"]:
            assert entry["probability"] >= entry["threshold"] and defect not in entry["labels"]
        for entry in examples["false_negatives"]:
            assert entry["probability"] < entry["threshold"] and entry["labels"][defect] > 0
        for entry in examples["uncertain"]:
            assert abs(entry["probability"] - entry["threshold"]) <= gallery["uncertain_margin"] + 1e-4


def test_markdown_report_is_current(gallery: dict[str, Any]) -> None:
    assert _script().report(gallery) == GALLERY.with_suffix(".md").read_text("utf-8")


def test_failure_examples_page_shows_only_freely_licensed_sources(gallery: dict[str, Any]) -> None:
    spec = importlib.util.spec_from_file_location("failure_examples", ROOT / "backend/scripts/failure_examples.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sample = next(iter(next(iter(gallery["defects"].values()))["examples"]["false_positives"]))
    source_id = sample["sample_id"].rsplit("-v", 1)[0]
    for licence, kept in (("CC0", True), ("Public domain", True), ("CC BY-SA 4.0", False)):
        sources = {s: {"license": "CC BY-SA 4.0"} for s in
                   {e["sample_id"].rsplit("-v", 1)[0] for d in gallery["defects"].values()
                    for entries in d["examples"].values() for e in entries}}
        sources[source_id] = {"license": licence}
        rows = module.free_examples(gallery, sources)
        assert all(r["source"]["license"] in module.FREE_LICENCES for r in rows)
        assert any(r["sample_id"] == sample["sample_id"] for r in rows) is kept

    page = (ROOT / "docs/failure-examples.md").read_text("utf-8")
    linked = re.findall(r"\(failure-examples/([^)]+\.jpg)\)", page)
    assert linked and all((ROOT / "docs/failure-examples" / name).is_file() for name in linked)
    assert "CC BY-SA" not in page
