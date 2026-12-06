"""Arithmetic of the benchmark's "inference + decision" figure (the Phase 0 latency budget)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def test_inference_and_decision_excludes_extraction_and_explanations() -> None:
    spec = importlib.util.spec_from_file_location("benchmark", ROOT / "backend/scripts/benchmark.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    timings: dict[str, float] = {"preprocess": 15.0, "sharpness": 60.0, "total": 200.0, "inference": 40.0,
                                 "sensitivity": 11.0, "regional": 19.0}
    payload: dict[str, Any] = {"processing_time_ms": 300.0, "timings_ms": timings}
    # 300 - 200 (extraction, decoding included) - 11 - 19 = 70: the model call (40) plus 30 ms of decision work
    assert module._inference_and_decision(payload) == 70.0
    del timings["sensitivity"], timings["regional"]  # older results lack them
    assert module._inference_and_decision(payload) == 100.0


def test_docker_latency_probe_refuses_non_http_urls_and_summarises() -> None:
    spec = importlib.util.spec_from_file_location("docker_latency", ROOT / "scripts/docker_latency.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert module.main(["x", "file:///etc/passwd", str(ROOT / "samples/images/02_blur.png"), "1"]) == 2
    assert module.describe([float(v) for v in range(1, 21)]) == "median 10.5 p95 19.0"
