"""Grouped cross-validation, metrics with undefined values, thresholds and calibration (Phase 3)."""

from __future__ import annotations

import numpy as np
import pytest

from ml.training.calibration import fit_binary_calibrator, fit_multiclass_calibrator
from ml.training.cv import fold_problems, grouped_folds
from ml.training.metrics import (
    best_f1_threshold,
    binary_metrics,
    expected_calibration_error,
    multiclass_metrics,
    multilabel_metrics,
)


def _groups(n_groups: int = 30, per_group: int = 6) -> tuple[list[str], list[str], np.ndarray]:
    groups = [f"g{g}" for g in range(n_groups) for _ in range(per_group)]
    sources = [f"s{g}-{k // 3}" for g in range(n_groups) for k in range(per_group)]  # two sources per group
    quality = np.array([k % 3 for _ in range(n_groups) for k in range(per_group)], dtype=np.int64)
    return groups, sources, quality


def test_grouped_folds_never_split_a_group_or_source() -> None:
    groups, sources, quality = _groups()
    folds = grouped_folds(groups, sources, quality, n_splits=5, seed=3)
    assert len(folds) == 5 and not fold_problems(folds, groups, sources)
    held = np.concatenate([h for _, h in folds])
    assert sorted(held.tolist()) == list(range(len(groups)))
    for train, test in folds:
        assert not set(np.asarray(groups)[train]) & set(np.asarray(groups)[test])
        assert not set(np.asarray(sources)[train]) & set(np.asarray(sources)[test])


def test_grouped_folds_are_deterministic() -> None:
    groups, sources, quality = _groups()
    first = grouped_folds(groups, sources, quality, n_splits=5, seed=3)
    second = grouped_folds(groups, sources, quality, n_splits=5, seed=3)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(first, second, strict=True))


def test_fold_problems_detect_leakage() -> None:
    groups, sources, quality = _groups()
    folds = grouped_folds(groups, sources, quality, n_splits=5, seed=3)
    train, test = folds[0]
    leaked = [(np.append(train, test[0]), test), *folds[1:]]
    problems = fold_problems(leaked, groups, sources)
    assert any("both" in p for p in problems)


def test_binary_metrics_known_values() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.3, 0.6, 0.2, 0.1, 0.1, 0.05])
    m = binary_metrics(y, p, 0.5)
    assert m["confusion"] == {"tn": 4, "fp": 1, "fn": 1, "tp": 2}
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3) and m["specificity"] == pytest.approx(0.8)
    assert m["roc_auc"] == pytest.approx(14 / 15) and m["undefined"] == {}
    assert m["prevalence"] == pytest.approx(3 / 8)


def test_undefined_metrics_are_none_with_a_reason_not_zero() -> None:
    no_positives = binary_metrics(np.zeros(4, dtype=int), np.array([0.1, 0.2, 0.3, 0.4]), 0.5)
    assert no_positives["recall"] is None and no_positives["average_precision"] is None
    assert no_positives["roc_auc"] is None and no_positives["f1"] is None and no_positives["precision"] is None
    assert set(no_positives["undefined"]) == {"precision", "recall", "f1", "roc_auc", "average_precision"}
    nothing_predicted = binary_metrics(np.array([1, 0, 0]), np.array([0.2, 0.1, 0.1]), 0.5)
    assert nothing_predicted["precision"] is None and nothing_predicted["f1"] == 0.0  # F1 is defined: tp=0, fn=1


def test_multilabel_aggregates_skip_undefined_components() -> None:
    truth = np.array([[1, 0], [0, 0], [1, 0], [0, 0]])
    probabilities = np.array([[0.9, 0.1], [0.2, 0.2], [0.8, 0.3], [0.1, 0.1]])
    m = multilabel_metrics(truth, probabilities, [0.5, 0.5], ["a", "b"])
    assert m["per_label"]["a"]["f1"] == 1.0 and m["per_label"]["b"]["f1"] is None
    assert m["macro_f1"] == 1.0 and m["macro_f1_labels_defined"] == 1
    assert m["micro_f1"] == 1.0 and m["exact_match_ratio"] == 1.0 and m["hamming_loss"] == 0.0


def test_multiclass_metrics_known_values() -> None:
    truth = np.array([0, 0, 1, 1, 2, 2])
    probabilities = np.eye(3)[[0, 1, 1, 1, 2, 0]] * 0.8 + 0.2 / 3
    m = multiclass_metrics(truth, probabilities, ["A", "B", "C"])
    assert m["confusion"]["matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["per_class"]["B"]["precision"] == pytest.approx(2 / 3) and m["per_class"]["B"]["recall"] == 1.0
    f1s = [m["per_class"][c]["f1"] for c in "ABC"]
    assert m["macro_f1"] == pytest.approx(np.mean(f1s))
    assert np.allclose(probabilities.sum(axis=1), 1.0) and m["log_loss"] is not None


def test_best_f1_threshold() -> None:
    y = np.array([1, 1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.3, 0.1])
    threshold, f1 = best_f1_threshold(y, p)
    assert f1 == pytest.approx(6 / 7)  # predict the top four: tp=3, fp=1
    assert 0.3 < threshold < 0.6
    assert np.array_equal(p >= threshold, np.array([1, 1, 1, 1, 0, 0], dtype=bool))
    with pytest.raises(ValueError):
        best_f1_threshold(np.zeros(3, dtype=int), p[:3])


def test_best_f1_threshold_breaks_ties_towards_one_half() -> None:
    y = np.array([1, 0, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.7, 0.55, 0.1])  # F1 2/3 at >=0.9 and at >=0.55: choose the one nearer 0.5
    threshold, f1 = best_f1_threshold(y, p)
    assert f1 == pytest.approx(2 / 3) and 0.1 < threshold < 0.55


def test_calibration_and_ece() -> None:
    rng = np.random.default_rng(0)
    raw = rng.uniform(size=2000)
    truth = (rng.uniform(size=2000) < raw**3).astype(int)  # raw scores are over-confident
    assert expected_calibration_error(truth.astype(float), raw**3, 10) < 0.03
    for method in ("sigmoid", "isotonic"):
        calibrator = fit_binary_calibrator(method, truth, raw, seed=0)
        mapped = calibrator.transform(raw)
        assert np.all((mapped >= 0) & (mapped <= 1))
        assert np.all(np.diff(mapped[np.argsort(raw)]) >= -1e-12)  # monotone
        assert expected_calibration_error(truth.astype(float), mapped, 10) < expected_calibration_error(
            truth.astype(float), raw, 10)
    assert np.array_equal(fit_binary_calibrator("none", truth, raw, 0).transform(raw), raw)
    probabilities = rng.dirichlet(np.ones(3), size=300)
    labels = np.array([rng.choice(3, p=row) for row in probabilities])
    multi = fit_multiclass_calibrator("isotonic", labels, probabilities, seed=0).transform(probabilities)
    assert np.allclose(multi.sum(axis=1), 1.0)
