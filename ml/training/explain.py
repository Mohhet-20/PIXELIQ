"""Global explanations of a trained bundle, each labelled with what kind of evidence it is.

* **Predictive importance (model-specific)**: what the fitted model relies on.
  - Permutation importance on the *validation* split. It is the drop in average precision (defect heads) or
    macro F1 and the rise in log loss (quality) when one feature's values are shuffled across images.
  - Family-level permutation importance. It shuffles all features of one family together, with the same row
    permutation, so correlated features inside a family cannot stand in for each other. Single-feature
    importance understates features that have a correlated partner; the family view does not.
  - Model-native views: standardised logistic-regression coefficients, or random-forest impurity importance.
    Impurity importance is computed on training data and favours features with many distinct values; it is
    reported for completeness only. HistGradientBoosting has no native importance.
* **Association (model-free)**: the univariate rank AUC of each feature between images with and without the
  defect on the *train* split, and pairs of strongly rank-correlated features (|Spearman| >= 0.9, train).

Neither kind is causal. A feature that a model relies on is a measurement that co-varies with a generated
degradation on this synthetic dataset. It does not cause the defect, and content confounders documented in
Phase 2 (smooth skies, facades, blue skies, grid-aligned content) can produce the same values.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score

from ml.features import FEATURE_NAMES
from ml.features.analysis import average_ranks, rank_auc
from ml.features.schema import FEATURE_SPECS
from ml.training.bundle import QualityModelBundle
from ml.training.data import SplitData
from ml.training.metrics import multiclass_metrics
from ml.training.targets import DEFECTS

F64 = NDArray[np.float64]
TOP_K = 8
CORRELATION_LEVEL = 0.9
FAMILY_OF = {spec.name: spec.family for spec in FEATURE_SPECS}
FAMILIES: tuple[str, ...] = tuple(dict.fromkeys(spec.family for spec in FEATURE_SPECS))


def _scores(bundle: QualityModelBundle, features: F64, data: SplitData) -> tuple[list[float], float, float]:
    defect_p = bundle.defect_probabilities(features)
    aps = [float(average_precision_score(data.defects[:, j], defect_p[:, j])) for j in range(len(bundle.defects))]
    quality = multiclass_metrics(data.quality, bundle.quality_probabilities(features), bundle.quality_classes)
    return aps, float(quality["macro_f1"]), float(quality["log_loss"])


def _permutation(bundle: QualityModelBundle, data: SplitData, column_sets: dict[str, list[int]], repeats: int,
                 seed: int) -> dict[str, Any]:
    base_aps, base_f1, base_loss = _scores(bundle, data.features, data)
    rng = np.random.default_rng(seed)
    drops: dict[str, list[tuple[list[float], float, float]]] = {name: [] for name in column_sets}
    for _ in range(repeats):
        for name, columns in column_sets.items():
            permutation = rng.permutation(len(data))
            shuffled = data.features.copy()
            shuffled[:, columns] = data.features[permutation][:, columns]
            aps, f1, loss = _scores(bundle, shuffled, data)
            drops[name].append(([b - a for b, a in zip(base_aps, aps, strict=True)], base_f1 - f1, loss - base_loss))
    result: dict[str, Any] = {"baseline": {"average_precision": dict(zip(bundle.defects, base_aps, strict=True)),
                                           "quality_macro_f1": base_f1, "quality_log_loss": base_loss},
                              "defects": {}, "quality": []}
    for j, defect in enumerate(bundle.defects):
        rows: list[dict[str, Any]] = []
        for name, runs in drops.items():
            values = np.array([run[0][j] for run in runs])
            rows.append({"name": name, "mean_ap_drop": round(float(values.mean()), 5),
                         "std": round(float(values.std()), 5)})
        result["defects"][defect] = sorted(rows, key=lambda r: -float(r["mean_ap_drop"]))
    for name, runs in drops.items():
        f1_drop, loss_rise = np.array([r[1] for r in runs]), np.array([r[2] for r in runs])
        result["quality"].append({"name": name, "mean_macro_f1_drop": round(float(f1_drop.mean()), 5),
                                  "std": round(float(f1_drop.std()), 5),
                                  "mean_log_loss_rise": round(float(loss_rise.mean()), 5)})
    result["quality"].sort(key=lambda r: -r["mean_log_loss_rise"])
    return result


def _native(bundle: QualityModelBundle) -> dict[str, Any]:
    names = list(FEATURE_NAMES)

    def top(values: F64, signed: bool) -> list[dict[str, Any]]:
        order = np.argsort(-np.abs(values))[:TOP_K]
        key = "standardised_coefficient" if signed else "impurity_importance"
        return [{"feature": names[i], key: round(float(values[i]), 5)} for i in order]

    output: dict[str, Any] = {}
    for label, models in (("defects", bundle.defect_models), ("quality", [bundle.quality_model])):
        estimator = models[0].named_steps["model"]
        if hasattr(estimator, "coef_"):
            if label == "defects":
                output[label] = {d: top(m.named_steps["model"].coef_[0], True)
                                 for d, m in zip(bundle.defects, models, strict=True)}
            else:
                output[label] = {c: top(estimator.coef_[k], True) for k, c in enumerate(bundle.quality_classes)}
            output[f"{label}_kind"] = "logistic-regression coefficient on signed-log1p, standardised features"
        elif hasattr(estimator, "feature_importances_"):
            if label == "defects":
                output[label] = {d: top(m.named_steps["model"].feature_importances_, False)
                                 for d, m in zip(bundle.defects, models, strict=True)}
            else:
                output[label] = top(estimator.feature_importances_, False)
            output[f"{label}_kind"] = "mean decrease in impurity (training data)"
        else:
            output[f"{label}_kind"] = "not available for this model family"
    return output


def _association(train: SplitData, features: Sequence[str]) -> dict[str, dict[str, float]]:
    index = {n: i for i, n in enumerate(FEATURE_NAMES)}
    result: dict[str, dict[str, float]] = {}
    for j, defect in enumerate(DEFECTS):
        positive = train.defects[:, j] == 1
        result[defect] = {f: round(rank_auc(train.features[positive, index[f]], train.features[~positive, index[f]]), 4)
                          for f in features}
    return result


def _correlated_pairs(train: SplitData) -> list[dict[str, Any]]:
    ranks = np.column_stack([average_ranks(train.features[:, i]) for i in range(train.features.shape[1])])
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.atleast_2d(np.corrcoef(ranks, rowvar=False))
    pairs = []
    for a in range(len(FEATURE_NAMES)):
        for b in range(a + 1, len(FEATURE_NAMES)):
            if np.isfinite(rho[a, b]) and abs(rho[a, b]) >= CORRELATION_LEVEL:
                pairs.append({"a": FEATURE_NAMES[a], "b": FEATURE_NAMES[b], "spearman": round(float(rho[a, b]), 3)})
    return sorted(pairs, key=lambda p: -abs(p["spearman"]))


def explain_bundle(bundle: QualityModelBundle, train: SplitData, validation: SplitData, *, repeats: int,
                   seed: int) -> dict[str, Any]:
    feature_sets = {name: [i] for i, name in enumerate(FEATURE_NAMES)}
    family_sets = {family: [i for i, n in enumerate(FEATURE_NAMES) if FAMILY_OF[n] == family] for family in FAMILIES}
    by_feature = _permutation(bundle, validation, feature_sets, repeats, seed)
    by_family = _permutation(bundle, validation, family_sets, repeats, seed + 1)
    top_features = sorted({row["name"] for rows in by_feature["defects"].values() for row in rows[:TOP_K]}
                          | {row["name"] for row in by_feature["quality"][:TOP_K]})
    return {
        "permutation_repeats": repeats,
        "permutation_split": "validation",
        "feature_permutation": by_feature,
        "family_permutation": by_family,
        "native": _native(bundle),
        "train_rank_auc_of_top_features": _association(train, top_features),
        "correlated_feature_pairs_train": _correlated_pairs(train),
        "feature_descriptions": {spec.name: {"family": spec.family, "unit": spec.unit, "description": spec.description}
                                 for spec in FEATURE_SPECS},
    }
