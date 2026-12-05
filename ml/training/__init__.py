"""Phase 3: target construction, leakage-safe training, model selection, evaluation and model bundles.

Modules:
  config        training.toml loading and validation
  targets       binary defect targets and the 3-class quality target, with label-integrity checks
  data          feature table + manifest loading, integrity checks, split-restricted access
  cv            photographer-grouped cross-validation folds and leakage checks
  models        candidate estimator factories (complete preprocessing + estimator pipelines)
  calibration   probability calibrators fitted on out-of-fold predictions; reliability metrics
  metrics       multi-label and multi-class metrics with explicit handling of undefined values
  selection     the training workflow: CV, hyperparameter choice, thresholds, calibration, family choice
  explain       coefficients, impurity importance, feature- and family-level permutation importance
  bundle        the persisted inference bundle, metadata, checksums and the test-evaluation guard
  report        Markdown rendering of the machine-readable results
"""
