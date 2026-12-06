"""The committed sample images: provenance, licences, and that the recorded predictions are current."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

from fastapi.testclient import TestClient

from pixeliq.main import create_app

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "samples"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("analyze_samples", ROOT / "backend/scripts/analyze_samples.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_samples_are_redistributable_test_split_images_with_matching_hashes() -> None:
    manifest = json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["images"]) >= 8
    covered = set()
    for entry in manifest["images"]:
        path = SAMPLES / entry["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        assert entry["split"] == "test"
        assert entry["source"]["license"] in ("CC0", "Public domain")
        assert entry["source"]["description_url"].startswith("https://commons.wikimedia.org/")
        covered |= {defect for defect, level in entry["labels"].items() if level}
    assert covered == {"blur", "underexposure", "overexposure", "noise", "compression", "corruption"}
    attribution = (SAMPLES / "ATTRIBUTION.md").read_text(encoding="utf-8")
    assert all(entry["source"]["description_url"] in attribution for entry in manifest["images"])


def test_recorded_sample_predictions_are_current(tmp_path: Path) -> None:
    script = _script()
    with TestClient(create_app(script.settings_for(tmp_path))) as client:
        results = script.analyse(client)
    recorded = json.loads((SAMPLES / "predictions.json").read_text(encoding="utf-8"))
    assert results == recorded, "run backend/scripts/analyze_samples.py and review the change"
    assert recorded["invalid/not_an_image.jpg"] == {"status_code": 415, "error_code": "UNSUPPORTED_MEDIA_TYPE"}
