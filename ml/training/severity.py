"""Per-defect severity models: 0 none, 1 mild, 2 moderate, 3 severe (the dataset's ordinal scale).

Two approaches produce the same output, a probability distribution over the four levels:

* ``multiclass``: one 4-class classifier. It ignores the order of the levels.
* ``ordinal``: the cumulative-link decomposition of Frank & Hall (2001). Three binary classifiers estimate
  P(severity > 0), P(severity > 1) and P(severity > 2). Their outputs are made non-increasing (running minimum),
  and the level probabilities are the differences: P(0) = 1 − P(>0), P(k) = P(>k−1) − P(>k), P(3) = P(>2).
  The order is built into the targets: "worse than moderate" is learned from mild-vs-severe contrasts too.

The predicted level is the arg-max of the distribution for both approaches, so the comparison is about the
models, not the decision rule. Severity is predicted directly from the 60 features; it is never derived
from a presence probability. Severity probabilities are not post-hoc calibrated, and no calibrated confidence
is claimed for them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from ml.training.models import class_probabilities, fit_estimator, positive_probability
from ml.training.targets import SEVERITY_LEVELS

F64 = NDArray[np.float64]
APPROACHES: tuple[str, ...] = ("multiclass", "ordinal")
N_LEVELS = len(SEVERITY_LEVELS)


@dataclass
class SeverityModel:
    """A fitted severity model for one defect."""

    approach: str
    family: str
    models: list[Pipeline]

    def probabilities(self, features: F64) -> F64:
        """(n, 4) probabilities of severity 0..3; rows sum to 1."""
        if self.approach == "multiclass":
            return class_probabilities(self.models[0], features, N_LEVELS)
        if self.approach == "ordinal":
            exceed = np.column_stack([positive_probability(m, features) for m in self.models])
            exceed = np.minimum.accumulate(np.clip(exceed, 0.0, 1.0), axis=1)
            first = 1.0 - exceed[:, :1]
            middle = exceed[:, :-1] - exceed[:, 1:]
            last = exceed[:, -1:]
            result: F64 = np.hstack([first, middle, last])
            return result
        raise ValueError(f"unknown severity approach {self.approach!r}")

    def predict(self, features: F64) -> NDArray[np.int64]:
        levels: NDArray[np.int64] = np.argmax(self.probabilities(features), axis=1).astype(np.int64)
        return levels


def fit_severity_model(approach: str, family: str, params: dict[str, Any], features: F64,
                       severity: NDArray[np.integer[Any]], seed: int) -> SeverityModel:
    y = np.asarray(severity, dtype=np.int64)
    if approach == "multiclass":
        return SeverityModel(approach, family, [fit_estimator(family, params, features, y, seed)])
    if approach == "ordinal":
        models = [fit_estimator(family, params, features, (y > k).astype(np.int64), seed)
                  for k in range(N_LEVELS - 1)]
        return SeverityModel(approach, family, models)
    raise ValueError(f"unknown severity approach {approach!r}")
