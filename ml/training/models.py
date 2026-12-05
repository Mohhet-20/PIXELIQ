"""Candidate estimators. Every candidate is a complete scikit-learn ``Pipeline`` (preprocessing + model).

Because preprocessing lives inside the pipeline, it is re-fitted on the training part of every fold and never
sees held-out, validation or test rows.

* ``dummy``: ``DummyClassifier(strategy="prior")`` predicts the training prevalence for every image. It is
  the reference level: any useful model must beat it.
* ``logistic_regression``: signed ``log1p`` compression (stateless), then ``StandardScaler``, then L2 logistic
  regression with ``class_weight="balanced"``. Several features (variances, ratios, counts) span orders of
  magnitude; the log compression keeps a few extreme images from dominating a linear model. The transform is
  fixed, so nothing is learned from data except the scaler's mean and variance.
* ``random_forest``: ``class_weight="balanced_subsample"`` (class weights recomputed per bootstrap sample).
* ``hist_gradient_boosting``: scikit-learn's histogram gradient boosting with early stopping disabled, so the
  number of iterations is the configured one and no internal validation split is drawn. No class weighting:
  in scikit-learn 1.9.1, ``class_weight`` switches the binning to a sample-weighted path that was 20–50 times
  slower on the development machine (6.6 s instead of 0.3 s per fit). Imbalance is instead handled by the
  per-defect decision thresholds; the log-loss objective already learns the minority class at 9–25 %
  prevalence. XGBoost is not installed in this project and is not added (``docs/model-training.md``).

Class weighting (logistic regression, random forest) is used because positives are a minority for every
defect (train prevalence 9–25 %). Decision thresholds are tuned afterwards for every family, so weighting
mainly helps a model learn the minority class rather than set its operating point.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

F64 = NDArray[np.float64]
LOGISTIC_MAX_ITER = 5000


def signed_log1p(values: F64) -> F64:
    """sign(x) * log(1 + |x|): monotone, defined for negative values, compresses heavy tails."""
    result: F64 = np.sign(values) * np.log1p(np.abs(values))
    return result


def make_estimator(family: str, params: dict[str, Any], seed: int) -> Pipeline:
    """A fresh, unfitted pipeline for ``family`` with ``params``. Works for binary and multi-class targets."""
    if family == "dummy":
        return Pipeline([("model", DummyClassifier(**params, random_state=seed))])
    if family == "logistic_regression":
        return Pipeline([
            ("log1p", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(**params, class_weight="balanced", max_iter=LOGISTIC_MAX_ITER,
                                         random_state=seed)),
        ])
    if family == "random_forest":
        return Pipeline([("model", RandomForestClassifier(**params, class_weight="balanced_subsample", n_jobs=-1,
                                                          random_state=seed))])
    if family == "hist_gradient_boosting":
        return Pipeline([("model", HistGradientBoostingClassifier(**params, early_stopping=False,
                                                                  random_state=seed))])
    raise ValueError(f"unknown model family {family!r}")


def fit_estimator(family: str, params: dict[str, Any], features: F64, target: NDArray[np.integer[Any]],
                  seed: int) -> Pipeline:
    """Fit a fresh pipeline and prepare it for bit-reproducible prediction.

    A random forest is fitted with all cores (each tree is seeded, so fitting is deterministic), but its
    ``predict_proba`` with several jobs adds per-tree probabilities in thread-completion order, which changes
    the last bits of the result between calls. Prediction is therefore switched to one job after fitting.
    """
    model = make_estimator(family, params, seed)
    model.fit(features, target)
    estimator = model.named_steps["model"]
    if isinstance(estimator, RandomForestClassifier):
        estimator.set_params(n_jobs=1)
    return model


def candidate_id(family: str, index: int) -> str:
    return f"{family}#{index}"


def positive_probability(model: Pipeline, features: F64) -> F64:
    """P(class 1) from a fitted binary pipeline; a model fitted on one class returns that class's certainty."""
    classes = list(model.classes_)
    probabilities = model.predict_proba(features)
    if 1 in classes:
        column: F64 = np.asarray(probabilities[:, classes.index(1)], dtype=np.float64)
        return column
    return np.zeros(features.shape[0], dtype=np.float64)


def class_probabilities(model: Pipeline, features: F64, n_classes: int) -> F64:
    """(n, n_classes) probabilities in class-index order, zero for classes absent from the training data."""
    probabilities = np.zeros((features.shape[0], n_classes), dtype=np.float64)
    raw = model.predict_proba(features)
    for column, label in enumerate(model.classes_):
        probabilities[:, int(label)] = raw[:, column]
    return probabilities
