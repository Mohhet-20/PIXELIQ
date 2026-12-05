"""Feature validation analysis on the dataset (descriptive statistics only; nothing is fitted).

The analysis answers four questions on one split (train by default, never test):

1. Distributions: are features finite, non-degenerate, and on plausible scales?
2. Paired directions: when a single known degradation is applied to a source image, does each feature
   that should respond move in the expected direction, relative to the clean variant of the *same*
   source? (``EXPECTED_DIRECTIONS`` states the hypotheses up front; agreement is reported, not tuned.)
3. Separability: rank AUC of each feature for "clean" vs "single defect present" per defect. This is a
   descriptive univariate check, not a model and not a threshold.
4. Texture vs noise: on clean images, how strongly does each noise estimator follow image texture
   (Spearman correlation with the Laplacian variance)?
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.data_engineering.labeling import DEFECTS

F64 = NDArray[np.float64]

# Hypotheses fixed before looking at results: operation -> [(feature, +1 increase / -1 decrease)].
EXPECTED_DIRECTIONS: dict[str, list[tuple[str, int]]] = {
    "gaussian_blur": [("sharp_laplacian_var", -1), ("sharp_tenengrad_mean", -1), ("sharp_edge_density", -1),
                      ("sharp_hf_energy_ratio", -1), ("sharp_multiscale_ratio", -1), ("contrast_local_mean", -1)],
    "motion_blur": [("sharp_laplacian_var", -1), ("sharp_tenengrad_mean", -1), ("sharp_edge_density", -1),
                    ("sharp_hf_energy_ratio", -1), ("sharp_multiscale_ratio", -1), ("contrast_local_mean", -1)],
    "defocus_blur": [("sharp_laplacian_var", -1), ("sharp_tenengrad_mean", -1), ("sharp_edge_density", -1),
                     ("sharp_hf_energy_ratio", -1), ("sharp_multiscale_ratio", -1), ("contrast_local_mean", -1)],
    "underexpose": [("lum_mean", -1), ("lum_median", -1), ("exposure_key_ev", -1), ("lum_dark_fraction", 1)],
    "overexpose": [("lum_mean", 1), ("lum_median", 1), ("exposure_key_ev", 1),
                   ("exposure_highlight_clip_fraction", 1)],
    "gaussian_noise": [("noise_sigma_global", 1), ("noise_sigma_flat_p10", 1), ("noise_sigma_cells_p50", 1),
                       ("noise_mad_residual", 1), ("noise_chroma_sigma_flat", 1)],
    "salt_pepper_noise": [("noise_impulse_fraction", 1), ("noise_sigma_global", 1)],
    "jpeg_compression": [("compression_blockiness_h", 1), ("compression_blockiness_v", 1),
                         ("compression_blockiness_mean", 1)],
    "jpeg_truncation": [("corrupt_uniform_midtone_row_fraction", 1), ("corrupt_constant_midtone_block_fraction", 1),
                        ("corrupt_longest_uniform_run", 1)],
    "band_loss": [("corrupt_row_jump_ratio", 1), ("corrupt_row_activity_jump_ratio", 1)],
    "block_shuffle": [("corrupt_row_jump_ratio", 1), ("corrupt_col_jump_ratio", 1)],
    "channel_dropout": [("corrupt_dead_channel_fraction", 1), ("color_cast", 1)],
}

NOISE_FEATURES = ("noise_sigma_global", "noise_sigma_flat_p10", "noise_sigma_cells_p50", "noise_mad_residual",
                  "noise_impulse_fraction", "noise_chroma_sigma_flat")


def average_ranks(values: F64) -> F64:
    """1-based ranks with ties replaced by their average rank."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    ranks: F64 = (upper - (counts - 1) / 2.0)[inverse]
    return ranks


def rank_auc(positive: F64, negative: F64) -> float:
    """Mann-Whitney AUC: P(feature of a positive > feature of a negative), ties counted 1/2."""
    if positive.size == 0 or negative.size == 0:
        raise ValueError("rank_auc needs at least one positive and one negative value")
    ranks = average_ranks(np.concatenate([positive, negative]))
    rank_sum = float(ranks[: positive.size].sum())
    return (rank_sum - positive.size * (positive.size + 1) / 2.0) / (positive.size * negative.size)


def spearman(a: F64, b: F64) -> float:
    ra, rb = average_ranks(a), average_ranks(b)
    if ra.std() == 0.0 or rb.std() == 0.0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def distributions(matrix: F64, names: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for index, name in enumerate(names):
        column = matrix[:, index]
        p01, p50, p99 = np.percentile(column, [1, 50, 99])
        rows.append({"feature": name, "min": float(column.min()), "p01": float(p01), "median": float(p50),
                     "p99": float(p99), "max": float(column.max()), "mean": float(column.mean()),
                     "std": float(column.std()), "zero_fraction": float(np.mean(column == 0.0)),
                     "non_finite": int((~np.isfinite(column)).sum())})
    return rows


def _single_operation(sample: Mapping[str, Any]) -> dict[str, Any] | None:
    """The operation of a single-degradation sample with severity >= 1, else None."""
    operations = sample["operations"]
    if sample["variant_kind"] not in ("single", "corruption") or len(operations) != 1:
        return None
    operation: dict[str, Any] = operations[0]
    return operation if operation["severity"] >= 1 else None


def paired_directions(samples: Sequence[Mapping[str, Any]], features: Mapping[str, Mapping[str, float]]
                      ) -> list[dict[str, Any]]:
    """Per (operation, feature): share of same-source pairs moving in the expected direction."""
    clean = {s["source_id"]: s["sample_id"] for s in samples if s["variant_kind"] == "clean"}
    tallies: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])  # agree, tie, disagree
    deltas: dict[tuple[str, str], list[float]] = defaultdict(list)
    for sample in samples:
        operation = _single_operation(sample)
        reference_id = clean.get(sample["source_id"])
        if operation is None or reference_id is None or sample["sample_id"] not in features \
                or reference_id not in features:
            continue
        for feature, sign in EXPECTED_DIRECTIONS.get(operation["op"], []):
            delta = features[sample["sample_id"]][feature] - features[reference_id][feature]
            key = (operation["op"], feature)
            tallies[key][0 if delta * sign > 0 else 1 if delta == 0 else 2] += 1
            deltas[key].append(delta)
    rows = []
    for (op, feature), (agree, tie, disagree) in sorted(tallies.items()):
        total = agree + tie + disagree
        rows.append({"operation": op, "feature": feature, "expected": "increase" if dict(
            EXPECTED_DIRECTIONS[op])[feature] > 0 else "decrease", "pairs": total, "agree": agree, "tie": tie,
            "disagree": disagree, "agreement": agree / total, "median_delta": float(np.median(deltas[(op, feature)]))})
    return rows


def separability(samples: Sequence[Mapping[str, Any]], features: Mapping[str, Mapping[str, float]],
                 names: Sequence[str], top: int = 5) -> dict[str, Any]:
    """Per defect: univariate rank AUC (clean vs single-defect samples) and severity medians."""
    clean_ids = [s["sample_id"] for s in samples if s["variant_kind"] == "clean" and s["sample_id"] in features]
    by_defect: dict[str, dict[int, list[str]]] = {defect: defaultdict(list) for defect in DEFECTS}
    for sample in samples:
        operation = _single_operation(sample)
        if operation is not None and sample["sample_id"] in features:
            by_defect[operation["defect"]][int(operation["severity"])].append(sample["sample_id"])
    result: dict[str, Any] = {}
    for defect, groups in by_defect.items():
        positive_ids = [sid for severity in sorted(groups) for sid in groups[severity]]
        if not positive_ids or not clean_ids:
            continue
        scores = []
        for name in names:
            auc = rank_auc(np.array([features[s][name] for s in positive_ids]),
                           np.array([features[s][name] for s in clean_ids]))
            scores.append((abs(auc - 0.5), name, auc))
        scores.sort(key=lambda item: (-item[0], item[1]))
        best = scores[0][1]
        medians = {"clean": float(np.median([features[s][best] for s in clean_ids]))}
        medians.update({f"severity_{sev}": float(np.median([features[s][best] for s in groups[sev]]))
                        for sev in sorted(groups)})
        result[defect] = {"positives": len(positive_ids), "negatives": len(clean_ids),
                          "top": [{"feature": name, "auc": round(auc, 4)} for _, name, auc in scores[:top]],
                          "best_feature_medians": {"feature": best, **medians}}
    return result


def texture_dependence(samples: Sequence[Mapping[str, Any]], features: Mapping[str, Mapping[str, float]]
                       ) -> dict[str, float]:
    """Spearman correlation, over clean images, of each noise feature with sharp_laplacian_var."""
    clean_ids = [s["sample_id"] for s in samples if s["variant_kind"] == "clean" and s["sample_id"] in features]
    texture = np.array([features[s]["sharp_laplacian_var"] for s in clean_ids])
    return {name: round(spearman(texture, np.array([features[s][name] for s in clean_ids])), 4)
            for name in NOISE_FEATURES}
