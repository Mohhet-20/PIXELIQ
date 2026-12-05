"""Post-hoc probability calibration, fitted only on train out-of-fold (OOF) probabilities.

An OOF probability for a training sample comes from a fold model that never saw that sample's photographer.
Fitting a calibrator on OOF probabilities, then applying it to the model refitted on the full train split, is
the ``ensemble=False`` scheme of scikit-learn's ``CalibratedClassifierCV``. Validation and test rows are never
used to fit a calibrator. Validation decides whether calibration is used, and which method.

* ``sigmoid`` (Platt scaling): logistic regression on logit(p).
* ``isotonic``: monotone, piecewise-constant mapping (``IsotonicRegression``); clipped outside the fitted range.
* Multi-class: one binary calibrator per class (one-vs-rest), then rows renormalised to sum to 1.

The full-train model is somewhat more confident than the fold models whose OOF outputs the calibrator saw.
That mismatch is why validation, not train, judges the result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

F64 = NDArray[np.float64]
_EPS = 1e-6


def _logit(probability: F64) -> F64:
    p = np.clip(probability, _EPS, 1.0 - _EPS)
    result: F64 = np.log(p / (1.0 - p))
    return result


@dataclass
class ProbabilityCalibrator:
    """Maps uncalibrated P(positive) to calibrated P(positive). ``method == "none"`` is the identity."""

    method: str
    sigmoid: LogisticRegression | None = None
    isotonic: IsotonicRegression | None = None

    def transform(self, probability: F64) -> F64:
        p = np.asarray(probability, dtype=np.float64)
        if self.method == "none":
            return p.copy()
        if self.method == "sigmoid" and self.sigmoid is not None:
            result: F64 = np.asarray(self.sigmoid.predict_proba(_logit(p)[:, None])[:, 1], dtype=np.float64)
            return result
        if self.method == "isotonic" and self.isotonic is not None:
            mapped: F64 = np.asarray(self.isotonic.predict(p), dtype=np.float64)
            return mapped
        raise ValueError(f"calibrator {self.method!r} is not fitted")


def fit_binary_calibrator(method: str, truth: NDArray[np.integer], probability: F64, seed: int
                          ) -> ProbabilityCalibrator:
    y = np.asarray(truth).astype(np.int64)
    if method == "none":
        return ProbabilityCalibrator("none")
    if np.unique(y).size < 2:
        raise ValueError("calibration needs both classes in the out-of-fold data")
    if method == "sigmoid":
        model = LogisticRegression(C=1e6, max_iter=1000, random_state=seed)
        model.fit(_logit(probability)[:, None], y)
        return ProbabilityCalibrator("sigmoid", sigmoid=model)
    if method == "isotonic":
        isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        isotonic.fit(probability, y)
        return ProbabilityCalibrator("isotonic", isotonic=isotonic)
    raise ValueError(f"unknown calibration method {method!r}")


@dataclass
class MulticlassCalibrator:
    """One-vs-rest binary calibrators, then renormalisation. ``method == "none"`` is the identity."""

    method: str
    per_class: list[ProbabilityCalibrator]

    def transform(self, probabilities: F64) -> F64:
        if self.method == "none":
            return np.asarray(probabilities, dtype=np.float64).copy()
        columns = np.column_stack([c.transform(probabilities[:, k]) for k, c in enumerate(self.per_class)])
        totals = columns.sum(axis=1, keepdims=True)
        uniform = np.full_like(columns, 1.0 / columns.shape[1])
        result: F64 = np.where(totals > 0, columns / np.where(totals > 0, totals, 1.0), uniform)
        return result


def fit_multiclass_calibrator(method: str, truth: NDArray[np.integer], probabilities: F64, seed: int
                              ) -> MulticlassCalibrator:
    y = np.asarray(truth).astype(np.int64)
    per_class = [fit_binary_calibrator(method, (y == k).astype(np.int64), probabilities[:, k], seed)
                 for k in range(probabilities.shape[1])]
    return MulticlassCalibrator(method, per_class)
