"""Per-image sensitivity of each presence head to its evidence measurements (controlled perturbation).

For each defect, each evidence feature (``feature_reference.json``: the head's most important features) is
replaced, one at a time and then all together, by its median in training images *without* that defect. The
frozen presence model and its calibrator are run again on the modified vectors; all other features are kept.
The change in calibrated probability shows how this model's output for *this* image responds to those
measurements.

It is not a causal explanation of the image: features are correlated (changing one alone can produce a vector
no real image would have), the reference median is one choice of baseline among many, and a small change does
not mean the measurement is irrelevant (another correlated feature may carry the same information).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.training.bundle import QualityModelBundle

SENSITIVITY_METHOD = (
    "Each evidence measurement is replaced, one at a time and then all together, by its median in training "
    "images without this defect; the presence model is run again with every other measurement unchanged.")
SENSITIVITY_NOTE = (
    "Shows how the model's output responds to these measurements for this image. It is not a cause in the image: "
    "measurements are correlated, and a modified set of measurements may not correspond to any real image.")


@dataclass(frozen=True)
class Perturbation:
    features: tuple[str, ...]
    values: tuple[float, ...]
    reference_values: tuple[float, ...]
    probability: float


@dataclass(frozen=True)
class DefectSensitivity:
    defect: str
    baseline_probability: float
    threshold: float
    single: tuple[Perturbation, ...]
    combined: Perturbation | None


def presence_sensitivity(bundle: QualityModelBundle, vector: NDArray[np.float64],
                         evidence: Mapping[str, Mapping[str, Any]]) -> dict[str, DefectSensitivity]:
    """Sensitivity of every presence head for one (60,) feature vector, in one batched model call."""
    index = {name: i for i, name in enumerate(bundle.feature_names)}
    rows: list[NDArray[np.float64]] = [vector]
    plan: list[tuple[int, bool, Sequence[Mapping[str, Any]]]] = []  # (defect index, combined?, features) per row
    for j, defect in enumerate(bundle.defects):
        items = list(evidence[defect]["features"])
        groups = [(False, [item]) for item in items] + ([(True, items)] if len(items) > 1 else [])
        for combined, changed in groups:
            modified = vector.copy()
            for item in changed:
                modified[index[item["name"]]] = float(item["train_without_defect"]["p50"])
            rows.append(modified)
            plan.append((j, combined, changed))
    probabilities = bundle.defect_probabilities(np.vstack(rows))
    single: dict[int, list[Perturbation]] = {j: [] for j in range(len(bundle.defects))}
    combined_of: dict[int, Perturbation] = {}
    for row, (j, together, replaced) in enumerate(plan, start=1):
        perturbation = Perturbation(
            features=tuple(item["name"] for item in replaced),
            values=tuple(float(vector[index[item["name"]]]) for item in replaced),
            reference_values=tuple(float(item["train_without_defect"]["p50"]) for item in replaced),
            probability=float(probabilities[row, j]))
        if together:
            combined_of[j] = perturbation
        else:
            single[j].append(perturbation)
    return {defect: DefectSensitivity(defect=defect, baseline_probability=float(probabilities[0, j]),
                                      threshold=float(bundle.thresholds[j]), single=tuple(single[j]),
                                      combined=combined_of.get(j))
            for j, defect in enumerate(bundle.defects)}
