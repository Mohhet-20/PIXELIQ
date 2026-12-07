# PIXELIQ — Model Training and Evaluation

Status: implemented, including the Phase 3 severity extension (2026-12-06). Code: `ml/training/`,
`ml/scripts/{train_models,freeze_model,evaluate_test,audit_training}.py`, configuration
`ml/configs/training.toml`. Generated reports in `ml/reports/`: `model_selection.{md,json}`,
`training_audit.{md,json}`, `test_evaluation.{md,json}` (evaluation 1, historical), `test_evaluation_2.{md,json}`
(evaluation 2, severity extension) and the test-use ledger `test_evaluations.jsonl`. Release bundle:
`ml/artifacts/release/`.

**Every metric in this document is measured on synthetic degradations of curated photographs.** None of it
establishes accuracy on real-world images (§10).

---

## 1. What is trained

| Task | Target | Model output | Decision |
|---|---|---|---|
| Defect presence (multi-label) | six binary targets: blur, underexposure, overexposure, noise, compression, corruption | six probabilities | probability ≥ that defect's frozen threshold |
| Defect severity (six ordinal heads) | per defect: 0 none, 1 mild, 2 moderate, 3 severe | per defect, four probabilities summing to 1 | arg-max |
| Overall quality (3-class) | ACCEPTABLE / DEGRADED / DEFECTIVE | three probabilities, summing to 1 | arg-max |

Inputs are the 60 Phase 2 features in schema order, schema 1.0.0, fingerprint
`4954989d7cd119f98bcc97225db1578d7b57703289958afe0629d945cbcf1119`. No other input is used: not container
metadata, not file names, not the generation parameters.

The three tasks are **separate models**. Severity is predicted from the features by its own heads; it is
never derived from a presence probability, and the presence heads and the quality classifier are exactly the
ones released before the extension (their validation predictions are bit-identical, §9). Because the models
are separate, a presence decision and a severity can disagree: the presence head can fire while the severity
head says 0, or the reverse. On test this happens for 0.2–1.7 % of images per defect (§7.2). Phase 4 must
define how the API resolves it; this phase reports it and does not hide it.

**Not trained in this phase.**
- The rule-based score.
- The out-of-distribution check.

## 2. Targets and label integrity (`ml/training/targets.py`)

Targets come only from fields that the Phase 1 generator wrote (`dataset-engineering.md` §6):

- **Defect `d` present** ⇔ `labels[d] ≥ 1`. `labels[d]` is the generator's severity 0–3, the maximum over
  the operations that produce `d`.
  - Compound samples are positive for every defect they contain.
  - Clean samples are negative for all six. So are benign samples, whose operations are all at severity 0,
    for example JPEG quality 93 or a 0.16-stop darkening.
  - Geometric operations (`hflip`) carry no label.
- **Severity of defect `d`** is `labels[d]` itself (0–3), read from the manifest, never inferred. For each
  operation the generator assigned the band (0 none, 1 mild, 2 moderate, 3 severe) from its parameter, or,
  for corruption, from the measured damaged fraction. A defect's severity is the maximum over the operations
  that produce it.
  - Every defect of a compound sample keeps its own severity (a compound with mild blur, severe noise and
    moderate compression has targets 1, 0, 0, 3, 2, 0).
  - Absent defects, including benign severity-0 operations, have severity 0.
  - `labels` must equal the severities recomputed from `operations` (`labels_disagree_with_operations`), so
    a severity that disagrees with its operation metadata stops the run. The full dataset has 0 such issues.
- **Quality class** is the manifest's `overall_quality`:
  - DEFECTIVE: corruption ≥ mild, or any defect severe, or at least 2 defects moderate or worse;
  - DEGRADED: any other image with a defect;
  - ACCEPTABLE: no defect.

Before training, every loaded sample is checked. Each problem is counted under a code, and the run stops with
every count listed. Nothing is dropped or repaired.

| Check | Code |
|---|---|
| labels, a defect key, `defects_present` or `operations` missing | `missing_labels` |
| unknown defect in `labels` or `defects_present` | `unknown_defect` |
| severity not an integer 0–3 | `invalid_severity` |
| quality not one of the three classes | `invalid_quality` |
| `defects_present` ≠ defects with severity ≥ 1 | `inconsistent_multilabel` |
| `overall_quality` ≠ `labeling.overall_quality(labels)` | `inconsistent_quality` |
| `labels` ≠ `labeling.labels_from_operations(operations)` | `labels_disagree_with_operations` / `invalid_operation` |

`ml/training/data.py` adds dataset-level checks. They run over the whole manifest and table, and read only
identities and split assignments:
- duplicate sample ids, duplicate source ids, duplicate feature records;
- features without a sample, and samples without features;
- non-finite or malformed feature values;
- a feature-table fingerprint that differs from the running extractor *or* from the fingerprint pinned in
  `training.toml`;
- a header that is not the schema order;
- an unknown split, a sample whose split or group differs from its source's;
- a group or source that appears in more than one split.

The full dataset passes every check: 0 issues.

## 3. Data use and leakage prevention

| Split | Samples / sources / photographers | Used for |
|---|---|---|
| train | 4,628 / 422 / 305 | fitting, cross-validation, hyperparameters, thresholds, calibrator fitting, the training-design audit (§12) |
| validation | 989 / 90 / 61 | choosing the model family (and, for severity, the approach); whether to calibrate and how |
| test | 998 / 91 / 63 | evaluation of a frozen bundle only; every use recorded in the ledger (two so far, §7) |

- **The test split is locked.**
  - `load_splits` raises `PermissionError` for `test` unless it receives a `TestSplitAccess` token.
  - Only `bundle.authorize_test_evaluation` creates that token, and only for a release that has a
    `freeze.json` and whose files still match the checksums recorded at freeze time.
  - The training script never requests the test split.
  - Run metadata records `test_split_loaded: false`.
- **Grouped cross-validation.**
  - `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261205)` on the train split.
  - Groups are `group_id` (the photographer, the unit the dataset split used); every source belongs to one
    group.
  - Stratification is on the 3-class quality.
  - `cv.fold_problems` verifies, before use, that no photographer or source is on both sides of any fold and
    that every sample is held out exactly once.
  - The report lists, for each fold, the shared groups and sources (all 0) and the per-defect prevalence
    (for example, corruption 0.088–0.091).
- **Why stratify on quality.** It is a defensible group-aware strategy for the multi-label target. Every
  source has the same variant plan, so grouping by photographer already balances defect prevalence, and
  stratifying on quality balances the remaining label. It does not *guarantee* per-defect balance, which is why
  the per-fold prevalence is reported. A multi-label alternative was audited and not adopted (§12).
- **No learned preprocessing outside a fold.** Every candidate is a complete scikit-learn `Pipeline`, refitted
  on the training rows of each fold. The only learned preprocessing is the logistic regression's
  `StandardScaler`; HistGradientBoosting bins internally. Calibrators are fitted on train out-of-fold
  probabilities (§5).
- **No feature selection.** All 60 features are used.

## 4. Candidates (`ml/training/models.py`, grids in `training.toml`)

| Family | Pipeline | Imbalance handling | Grid |
|---|---|---|---|
| Dummy | `DummyClassifier(strategy="prior")` | — | — |
| Logistic regression | signed log1p (fixed) → `StandardScaler` → L2 `LogisticRegression` | `class_weight="balanced"` | C ∈ {0.1, 1, 10} |
| Random forest | `RandomForestClassifier(300 trees, max_features="sqrt")` | `class_weight="balanced_subsample"` | min_samples_leaf ∈ {1, 4} |
| HistGradientBoosting | `HistGradientBoostingClassifier`, early stopping off | per-defect thresholds (see below) | (lr 0.1, 200 it., 15 leaves), (lr 0.05, 300 it., 31 leaves) |

- **Signed log1p.** It is used because many features (variances, ratios) span orders of magnitude.
- **No class weights for HistGradientBoosting.** In scikit-learn 1.9.1, `class_weight` switches binning to a
  sample-weighted path, which was much slower here: training took 4.8× longer over the same 30 fits (§12,
  `ml/reports/training_audit.md`).
- **Defect models.** Each defect model is six independent binary classifiers (binary relevance) that share the
  features.
- **Dependencies.** XGBoost and SHAP are not installed and were not added: scikit-learn covers gradient
  boosting, and permutation importance covers global explanations (§8).
- **Determinism.**
  - Fixed seeds throughout.
  - Random forests are fitted with all cores but predict with one job. With several jobs, `predict_proba`
    adds per-tree probabilities in thread order and changes the last bits.
  - HistGradientBoosting gave identical probabilities with 1, 2, 4 and 8 threads.

## 5. Selection, thresholds and calibration (`ml/training/selection.py`)

| Decision | Decided by |
|---|---|
| Hyperparameters within a family | defects: mean out-of-fold average precision over the six heads; quality: out-of-fold macro F1 |
| Per-defect threshold | max F1 on train out-of-fold probabilities (midpoint to the next lower score; ties → nearest 0.5) |
| Model family | validation macro F1 (defects at the out-of-fold thresholds). Within 0.01: secondary metric, then simplest family |
| Calibration (none / sigmoid / isotonic) | calibrator fitted on train out-of-fold probabilities; kept only if it lowers the validation Brier score by > 0.0005 |

Notes on these decisions:
- **Thresholds and calibration.** When a calibrator is chosen, thresholds are re-derived on the calibrated
  out-of-fold probabilities.
- **Calibration of the quality classifier.** It uses one-vs-rest calibrators followed by renormalisation.
- **Final fit.** Final models are fitted on train only. Validation took part in selection, so validation
  metrics are slightly optimistic (§7).

## 6. Results: cross-validation and validation

Source: `ml/reports/model_selection.md`.
- **CV:** out-of-fold predictions on train.
- **Validation:** the validation split, which was used for selection.

### Defect presence

| Family (best config) | CV mean AP | Validation macro F1 | Validation mean AP |
|---|---|---|---|
| Dummy | 0.192 | 0.324 | 0.197 |
| Logistic regression (C = 1) | 0.958 | 0.899 | 0.947 |
| Random forest (leaf 1) | 0.975 | 0.924 | 0.970 |
| **HistGradientBoosting #1** | **0.984** | **0.942** | **0.979** |

Out-of-fold AP per head of the selected model:

| Head | CV AP |
|---|---|
| blur | 0.985 |
| underexposure | 0.997 |
| overexposure | 0.986 |
| noise | 0.979 |
| compression | 0.999 |
| corruption | 0.957 |

**Calibration.** Isotonic calibration was selected. It lowered the validation mean Brier score from 0.019 to
0.017 and the mean ECE from 0.018 to 0.008.

**Thresholds:**

| Head | Threshold |
|---|---|
| blur | 0.491 |
| underexposure | 0.439 |
| overexposure | 0.502 |
| noise | 0.446 |
| compression | 0.467 |
| corruption | 0.395 |

### Overall quality

| Family | CV macro F1 | Validation macro F1 | Validation Brier |
|---|---|---|---|
| Dummy | 0.206 | 0.207 | 0.629 |
| Logistic regression (C = 10) | 0.815 | 0.810 | 0.283 |
| Random forest | 0.891 | 0.875 | 0.197 |
| **HistGradientBoosting #1** | **0.909** | **0.910** | 0.161 |

**Calibration.** Sigmoid calibration was selected. It lowered the validation Brier score from 0.161 to 0.149
and the top-label ECE from 0.062 to 0.007.

HistGradientBoosting won both tasks outright: no family came within the 0.01 tie margin.

### Severity (extension)

Approaches (`ml/training/severity.py`), both producing a distribution over the four levels, decided by
arg-max:
- **multiclass:** one 4-class classifier; ignores the order of the levels;
- **ordinal:** the Frank & Hall decomposition: three binary classifiers for P(severity > 0), P(> 1), P(> 2),
  made non-increasing and differenced into level probabilities.

Families: dummy, logistic regression and HistGradientBoosting, with the same grids as presence. Random forests
were not tried: they were dominated on presence and give the largest artifacts. Hyperparameters per
family/approach: lowest train-CV mean (over the six heads) **macro-averaged MAE**, the mean of the MAE for each
true level. Plain MAE is dominated by level 0 (75–90 % of samples), so a model that predicts "none" too often
scores well on it; macro-MAE does not reward that. Choice between pairs: lowest validation macro-MAE; within
0.01, highest validation quadratic-weighted kappa; within 0.01 of that, the simplest.

| family/approach (best config) | CV mean macro-MAE | Validation mean macro-MAE | Validation mean MAE | Validation mean QW κ | Validation mean macro F1 |
|---|---|---|---|---|---|
| Dummy (prior) | 1.500 | 1.500 | 0.420 | undefined | 0.222 |
| Logistic regression, multiclass (C = 1) | 0.238 | 0.262 | 0.155 | 0.843 | 0.715 |
| Logistic regression, ordinal (C = 10) | 0.343 | 0.371 | 0.148 | 0.860 | 0.662 |
| **HistGradientBoosting #0, multiclass** | 0.247 | **0.255** | 0.078 | 0.918 | 0.809 |
| HistGradientBoosting #0, ordinal | 0.228 | 0.258 | 0.078 | 0.925 | 0.793 |

**Selected: HistGradientBoosting #0 (learning rate 0.1, 200 iterations, 15 leaves), multiclass.** Three pairs
were within 0.01 of the best validation macro-MAE. Of those, both HGB pairs were within 0.01 of the best κ, and
multiclass is simpler. The ordinal decomposition was better on CV macro-MAE (0.228 vs 0.247) but not on
validation (0.258 vs 0.255). The evidence does not separate the two, so the simpler model was kept. For
logistic regression the ordinal decomposition was clearly worse on macro-MAE.

Severity probabilities are **not calibrated** and no calibrated confidence is claimed for them.

**Reading the severity metrics.** "Mean" in every table means the mean over the six defects.

| Metric | Definition | What it rewards or hides |
|---|---|---|
| MAE | mean of \|predicted level − true level\| over all images | dominated by level 0 (see below) |
| macro-MAE | MAE computed separately for true levels 0, 1, 2 and 3, then averaged with equal weight | every level counts equally; the selection metric |
| MAE when present | MAE over images whose true level is ≥ 1 | error on the images that actually have the defect |
| QW κ | quadratic-weighted Cohen's κ: agreement corrected for chance, with errors penalised by the squared level distance | 1 is perfect, 0 is chance; undefined when the truth or the prediction is constant |
| macro F1 | F1 of each level as an unordered class, averaged with equal weight over the four levels | ignores how far off a wrong level is |

**Why plain MAE looks much lower than the others.**
- For any one defect, 74–91 % of test images have level 0, and level 0 is easy: test recall ≥ 0.99 for every
  defect. Those near-zero errors make up most of the plain MAE.
- On test, blur has MAE 0.135, but macro-MAE 0.360 and MAE when present 0.467.
- A model that always predicts 0 shows the effect. The dummy baseline on validation has a mean MAE of 0.420,
  which looks moderate, but its macro-MAE is 1.500 and its κ is undefined.
- Plain MAE is therefore reported but never used for selection.

Validation, per defect (selected model):

| defect | macro-MAE | MAE when present | QW κ | macro F1 |
|---|---|---|---|---|
| blur | 0.392 | 0.511 | 0.865 | 0.729 |
| underexposure | 0.085 | 0.108 | 0.976 | 0.913 |
| overexposure | 0.410 | 0.545 | 0.904 | 0.644 |
| noise | 0.256 | 0.346 | 0.907 | 0.871 |
| compression | 0.114 | 0.148 | 0.980 | 0.887 |
| corruption | 0.274 | 0.360 | 0.877 | 0.812 |

## 6b. What the model adds over hand rules (`ml/scripts/rule_baseline.py`)

A threshold baseline (one measurement per defect, as a hand rule would use) was built after Phase 3, without touching the model,
its thresholds or the test split. For each defect it uses the one measurement whose F1-optimal threshold scores
best on **train**; severity cut-points on the same measurement are fitted on train, and the overall class is the
dataset's own labelling rule applied to those severities. Rules and frozen model are scored on **validation**
(`ml/reports/rule_baseline.md`; the model's figures there are slightly optimistic because validation took part
in its selection).

| Validation | Rule (one feature per defect) | Frozen model |
|---|---|---|
| Presence macro F1 | 0.767 | 0.942 |
| Presence mean ROC-AUC | 0.885 | 0.994 |
| Severity mean QW κ | 0.742 | 0.918 |
| Overall quality accuracy / macro F1 | 0.713 / 0.710 | 0.903 / 0.910 |

**Where a single measurement is nearly enough.** Over- and underexposure (rule F1 0.919 and 0.907 against
0.954 and 0.975) and compression (0.923 against 0.988): brightness percentiles, histogram occupancy and 8-px
blockiness are direct physical measures of these defects.

**Where learning matters.** Corruption (0.403 against 0.886): each corruption type (truncation, block shuffle,
band loss, channel dropout) moves a different measurement, so no one threshold covers them. Noise (0.703
against 0.915) and blur (0.750 against 0.932): the best single measures also respond to scene texture, and to
other degradations in the same image. Even on isolated degradations, the blur rule reaches only 0.828 (model
0.942) because one threshold cannot suit both smooth and textured scenes. Severity and the overall class
gain most, because they need several measurements at once.

## 7. Test evaluations

The test split has been evaluated **twice**. Every use is recorded in the append-only ledger
`ml/reports/test_evaluations.jsonl`.

| # | Date | Bundle (model.joblib SHA-256) | Kind | Tasks | Report |
|---|---|---|---|---|---|
| 1 | 2026-12-05 18:51 UTC | `657ada74…3c52` (presence + quality) | first | presence, quality | `test_evaluation.{md,json}` |
| 2 | 2026-12-05 20:13 UTC | `275dd294…30bb` (presence + severity + quality) | declared extension | presence, severity, quality | `test_evaluation_2.{md,json}` |

### 7.1 Evaluation 1: original presence and quality (historical)

Source: `ml/reports/test_evaluation.md`, kept byte-for-byte as written. Nothing was changed in response to
it. Evaluation 2 reproduced every presence and quality figure below exactly, because those components are
unchanged.

**Defect heads:**

| Head | Precision | Recall | F1 | ROC-AUC | AP |
|---|---|---|---|---|---|
| blur | 0.952 | 0.922 | 0.937 | 0.995 | 0.983 |
| underexposure | 0.979 | 0.984 | 0.981 | 1.000 | 0.998 |
| overexposure | 0.950 | 0.962 | 0.956 | 0.997 | 0.984 |
| noise | 0.953 | 0.914 | 0.933 | 0.994 | 0.979 |
| compression | 0.984 | 0.992 | 0.988 | 0.999 | 0.995 |
| corruption | 0.888 | 0.888 | 0.888 | 0.987 | 0.923 |

**Defect aggregates:**

| Macro F1 | Micro F1 | Weighted F1 | Exact-match ratio |
|---|---|---|---|
| 0.947 | 0.953 | 0.952 | 0.892 |

**Quality classifier:**

| Accuracy | Macro F1 | Weighted F1 | Macro OvR ROC-AUC | Brier | Top-label ECE |
|---|---|---|---|---|---|
| 0.907 | 0.914 | 0.907 | 0.979 | 0.143 | 0.019 |

Per-class F1: ACCEPTABLE 0.946, DEGRADED 0.892, DEFECTIVE 0.903. Most errors are DEGRADED ↔ DEFECTIVE
confusions: 32 and 41 of the 998 samples.

Test and validation figures are close (defect macro F1 0.947 vs 0.942). There is no sign that selection
over-fitted the validation split.

**Weaknesses the test confirmed:**

| Observation | Test result |
|---|---|
| Block shuffle is the hardest corruption | corruption recall 0.68 (22 samples); the compression head fires on 18 % of block-shuffled images; quality accuracy 0.59 |
| The noise head fires on JPEG-compressed images | 11 % (validation also 11 %) |
| Motion blur recall | 0.86 (Gaussian and defocus blur: 1.00) |
| Recall falls as defects combine | micro recall 0.97 (1 defect), 0.94 (2), 0.92 (3); noise is detected in 63 % of compound samples against 77 % truly noisy |
| Overexposure: quality-class accuracy 0.76 | presence is detected (98 %), but the quality class depends on severity (severe = DEFECTIVE), which the features separate less well |
| False alarms on clean / benign images | 0–2 % per head on clean images; overexposure 7 % on benign images |

### 7.2 Evaluation 2: severity extension (not an untouched test set)

Source: `ml/reports/test_evaluation_2.md`. **Disclosure:** this used a test split that had already been
evaluated once, for the original presence and quality bundle. The expanded bundle therefore did not have a
completely untouched test set:
- The presence and quality figures in evaluation 2 are the same models on the same data as evaluation 1.
  They are not a fresh estimate.
- The severity heads had never been evaluated on test before. They were selected on train CV and validation
  only, and nothing was tuned on test. The severity figures are the first look at test *for severity*.
- The test split, its photographers and its labels were nonetheless visible to the person running both
  evaluations.

The bundle was frozen and its checksum and feature fingerprint verified before the test split was loaded.
The guard refused the run until an extension reason was declared.

| | mean MAE | mean macro-MAE | mean MAE when present | mean QW κ | mean macro F1 |
|---|---|---|---|---|---|
| Validation (used for selection) | 0.078 | 0.255 | 0.336 | 0.918 | 0.809 |
| **Test** | 0.070 | 0.227 | 0.297 | 0.928 | 0.812 |

| defect | MAE | macro-MAE | MAE when present | QW κ | macro F1 | \|error\| = 0 / 1 / 2 / 3 |
|---|---|---|---|---|---|---|
| blur | 0.135 | 0.360 | 0.467 | 0.906 | 0.703 | 889 / 87 / 18 / 4 |
| underexposure | 0.032 | 0.106 | 0.134 | 0.974 | 0.903 | 970 / 24 / 4 / 0 |
| overexposure | 0.090 | 0.385 | 0.509 | 0.922 | 0.648 | 918 / 72 / 6 / 2 |
| noise | 0.076 | 0.187 | 0.247 | 0.922 | 0.896 | 951 / 25 / 15 / 7 |
| compression | 0.043 | 0.124 | 0.168 | 0.978 | 0.870 | 955 / 43 / 0 / 0 |
| corruption | 0.046 | 0.199 | 0.258 | 0.868 | 0.853 | 970 / 14 / 10 / 4 |

Per-level precision, recall and F1, the confusion matrices and the support per level are in the report.

What the results show:
- **Most errors are one level off.** Across all 5,988 defect-level predictions, 4.4 % are off by one level,
  0.9 % by two and 0.3 % by three.
- **Blur and overexposure severity are weak.**
  - Blur moderate: recall 0.36. 29 of 87 moderate-blur images are called severe.
  - Overexposure mild/moderate: F1 0.49 / 0.44.
  - Their bands are narrow parameter ranges with sharp edges, and the features separate neighbouring
    bands poorly.
- **Underexposure, compression and noise severity are reliable on this distribution:** QW κ ≥ 0.92 and
  macro F1 ≥ 0.87.
- **Corruption severity** follows measured damaged area. By operation, the MAE is 0.17 for band loss, 0.38 for
  channel dropout and 0.50 for block shuffle.
- **Compound images are harder.** MAE on compound samples: blur 0.57, noise 0.36.
- **Presence and severity agreement** is 98.3–99.8 % per defect. Disagreement is mostly "presence fires,
  severity 0" (blur 15, noise 12 of 998).

## 8. Explainability (`ml/training/explain.py`, validation split)

The analysis separates three things.

- **Predictive importance.**
  - Main measure: permutation importance on validation (5 repeats). For each defect head it is the drop in
    average precision when one feature is shuffled. For the quality classifier it is the rise in log loss and
    the drop in macro F1.
  - Family-level variant: every feature of one family is shuffled with the same row permutation. 37 feature
    pairs have |Spearman| ≥ 0.9 on train (for example, `exposure_highlight_clip_fraction` with
    `region_highlight_clip_tile_max` at 0.989). Shuffling a single feature therefore understates features
    whose correlated partner is still intact.
  - HistGradientBoosting has no native importance. Logistic-regression coefficients and random-forest impurity
    importances are computed only when those families are selected.
- **Association.** The univariate rank AUC on train, shown next to each top feature.
- **Causation.** Neither of the above is causal. A model that relies on a feature shows that, on this synthetic
  dataset, the measurement co-varies with a generated degradation. Content can produce the same values
  (`feature-extraction.md` §4.6).

| Head | Family-level AP drop (top 2) | Most relied-on features (AP drop) | What they measure |
|---|---|---|---|
| blur | sharpness 0.49, noise 0.03 | `sharp_gradient_p99` 0.028, `sharp_tile_max` 0.026, `sharp_multiscale_ratio` 0.013 | strongest edges, sharpest region, fine-to-coarse detail ratio. Each single drop is small because 12 sharpness features are redundant; the family drop is large |
| underexposure | exposure 0.81 | `hist_occupied_fraction` 0.216 | share of the 256 luma levels in use; darkening compresses the histogram |
| overexposure | exposure 0.81 | `exposure_highlight_clip_fraction` 0.140, `lum_p95` 0.012 | clipped highlights, bright percentiles |
| noise | noise 0.59, **compression 0.09** | `noise_chroma_sigma_flat` 0.309, `noise_sigma_flat_p10` 0.059, `noise_impulse_fraction` 0.053 | chroma noise in flat areas, flat-area σ, isolated outlier pixels. JPEG removes chroma noise, so compression features also inform this head; this matches its 11 % false alarms on JPEG images |
| compression | compression 0.66, noise 0.06 | `compression_blockiness_mean` 0.158, `noise_chroma_sigma_flat` 0.042 | 8-px grid periodicity; chroma smoothing by JPEG |
| corruption | corruption 0.73, noise 0.22, **compression 0.20** | `corrupt_dead_channel_fraction` 0.145, `corrupt_longest_uniform_run` 0.135, `corrupt_row_activity_jump_ratio` 0.079, **`compression_blockiness_h` 0.071** | missing channel, constant fill rows, abrupt change of row detail; **8-px grid steps** |

**The Phase 2 blockiness confound is confirmed.** The corruption head relies partly on horizontal blockiness,
because block shuffle and re-encoded truncation put steps on the 8-px grid. Conversely, the compression head
fires on 18 % of block-shuffled test images. An image with genuine grid-aligned content, or a JPEG with damage,
can therefore be misattributed between the two heads.

**Overall quality.** The family-level log-loss rise is: compression 0.78, exposure 0.53, noise 0.50,
corruption 0.23, sharpness 0.19, colour 0.02, contrast 0.01. Colour and contrast features carry almost no
information for these labels; that is expected, because no degradation targets them.

## 9. Artifacts and reproducibility

| Path | Content | In Git |
|---|---|---|
| `ml/artifacts/runs/<run_id>/` | every training run: `model.joblib`, `metadata.json`, `training_results.json`, `model_selection.md` | no (ignored) |
| `ml/artifacts/release/model.joblib` | complete inference bundle (format 2.0): 6 presence pipelines, their calibrators and thresholds, 6 severity pipelines, quality pipeline and calibrator (8.6 MB) | yes (release convention) |
| `ml/artifacts/release/metadata.json` | model version, run id, timestamp, targets, model families/params/pipelines, preprocessing, calibration, thresholds, feature names/order/fingerprint, dataset manifest and feature-table SHA-256s, split counts, CV strategy and group key, seeds, full training config + SHA-256, runtime versions, validation metrics and prediction hashes, model SHA-256 | yes |
| `ml/artifacts/release/freeze.json` | frozen file checksums, reproduction evidence | yes |
| `ml/reports/model_selection.{md,json}`, `training_audit.{md,json}`, `test_evaluation*.{md,json}`, `test_evaluations.jsonl` | reports and the test-use ledger | yes (report convention, like the dataset card) |

The released bundle:

| Item | Value |
|---|---|
| Model version | `pixeliq-hist_gradient_boosting-20261205-1201ad5d` |
| Run | `20261205T200252Z-1201ad5d` |
| Bundle format | 2.0 (format 1.0 bundles are refused) |
| `model.joblib` SHA-256 | `275dd294ccaf23cea633be7f288ea33a22b64f4a2c62b213981de835942030bb` |
| `metadata.json` SHA-256 | `da709afac77543c72af0f6e597b02df0060c7aee7f6cb898254c20ffc5530fdb` |
| Training config SHA-256 | `1201ad5d…` |
| Validation prediction SHA-256 | presence `90041bf4…`, quality `92d27575…` (both identical to the superseded release), severity `6a4c19e6…` |
| `freeze.json` SHA-256 | `9602214fff45fe31d74900416f3f67d01434cbad4fb4cd330cf2958670915f67` |

**Historical release (superseded, evaluated in test evaluation 1).** It was replaced in
`ml/artifacts/release/` by the expanded bundle. Its record is kept in this table, in
`ml/reports/test_evaluation.{md,json}` and in the first ledger entry. The bundle files themselves are not in
Git: the run directory `ml/artifacts/runs/20261205T184358Z-e54bc059/` is git-ignored and local. The current
code does not regenerate that file, because it writes format 2.0 and the loader refuses format 1.0. The current
release reproduces the old presence and quality components exactly: their validation prediction hashes are
identical.

| Item | Value |
|---|---|
| Model version | `pixeliq-hist_gradient_boosting+hist_gradient_boosting-20261205-e54bc059` |
| Run | `20261205T184358Z-e54bc059` |
| `model.joblib` SHA-256 | `657ada74692f25b8f2950c12fb72d8bc887a9a8cf237e933ac00cc9db9023c52` |
| `metadata.json` SHA-256 | `5b15c7e90b0b968e247068732d67bba60568756da4367c549e828736ee79427d` |
| `test_evaluation.json` / `.md` SHA-256 (byte-for-byte unchanged since evaluation 1) | `83c90e7f8d1446165236329b42a4e58a238f0ebb70aa33e8a358689afb8de3d4` / `d219d536276f13c85d775d5eb48d767cad714be86b621962a543395c39b90058` |
| Runtime | Python 3.11.9, scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1, joblib 1.6.0 |

**Inference interface (for Phase 4).** `QualityModelBundle.predict(features)` returns a frozen
`BundlePrediction`. It takes an `(n, 60)` float array in schema order. `features_from_mapping(dict)` builds
that array from feature names and raises `ValueError` for missing or unknown names or non-finite values.

| Field | Type / shape | Meaning |
|---|---|---|
| `defect_names` | tuple of 6 str | blur, underexposure, overexposure, noise, compression, corruption |
| `defect_probabilities` | float64 (n, 6) | calibrated presence probability |
| `defect_decisions` | int8 (n, 6) | 1 if probability ≥ the frozen threshold |
| `severity` | int64 (n, 6) | 0–3, arg-max of `severity_probabilities` |
| `severity_probabilities` | float64 (n, 6, 4) | per defect, P(level 0..3); uncalibrated |
| `quality_classes` | tuple of 3 str | ACCEPTABLE, DEGRADED, DEFECTIVE |
| `quality_probabilities` | float64 (n, 3) | calibrated, rows sum to 1 |
| `quality_class` | tuple of n str | arg-max class name |
| `model_version`, `feature_schema_fingerprint` | str | identify the bundle and the feature schema it requires |

**Presence vs severity (for Phase 4).**
- `predict()` returns each head's raw output. Decisions use the frozen threshold, and severity is the
  arg-max of the severity heads. Nothing is edited to make them agree, and there is no per-prediction
  consistency field.
- Two disagreements are possible: decision 1 with severity 0, and decision 0 with severity ≥ 1. On test they
  occur for 0.2–1.7 % of images per defect, mostly decision 1 with severity 0.
- The only consistency indicator is evaluation-level: `presence_severity_agreement` in the evaluation
  reports. It counts a head as agreeing when decision = 1 exactly when severity ≥ 1.
- Phase 4 must choose and document how the API reports a disagreement (for example, show both and mark the
  finding uncertain). It must not overwrite either raw output or report a consistency the models did not
  produce.

Wrong shapes, NaN or infinite values raise `ValueError`. `load_bundle` refuses a changed checksum, a
different feature schema or a bundle format other than 2.0.

**Loading safety.**
- `model.joblib` is a pickle. `load_bundle` verifies its SHA-256 against `metadata.json` *before*
  unpickling, then refuses a bundle whose feature names or fingerprint differ from the running extractor.
- It logs a warning if the scikit-learn version differs. Pickles are not guaranteed to load across
  scikit-learn versions, which is why the version is pinned in `ml/requirements.txt`.
- Load only bundles produced by this repository.

**Reproduce** (from the repository root, after building the dataset and features):

```powershell
.venv\Scripts\python -m ml.scripts.train_models                                   # ~10-13 min on the dev laptop
.venv\Scripts\python -m ml.scripts.freeze_model --run ml\artifacts\runs\<run_id>  # reproduces validation predictions bit for bit
.venv\Scripts\python -m ml.scripts.evaluate_test                                  # refuses a used split unless --extension REASON is declared
```

`freeze_model` reloads the bundle, checks that the manifests and feature table are unchanged, recomputes the
validation probabilities and compares their SHA-256 with those recorded at training time. It refuses to
overwrite a frozen release without `--replace`.

`evaluate_test` refuses to run on an unfrozen release or on modified release files. Every evaluation is
appended to `ml/reports/test_evaluations.jsonl`. The ledger is seeded from the legacy `test_evaluation.json`
if missing, and reports are numbered and never overwritten.
- **Same model again:** refused unless `--allow-repeat`.
- **A different model on a split already used:** refused unless `--extension REASON` declares why. That
  report lists every earlier use and the reason, and says plainly that it is not a first look.

## 10. What the system can and cannot reliably detect

**On this synthetic distribution, the test results show reliable detection of:**
- global synthetic blur (Gaussian, defocus; motion slightly less);
- global exposure shifts;
- additive Gaussian and impulse noise;
- JPEG compression at quality ≤ 45 (the labelled bands; quality ≥ 88 is labelled none);
- fill-type corruption (truncation, band loss) and most channel dropout.

**Not reliable, or not established:**
- **Real-world defects.** Real images have optical blur, sensor noise (signal-dependent, demosaiced,
  denoised), camera-processed JPEG, partial failures and mixed causes. None of this was in training. Synthetic
  test performance does not transfer by assumption; Phase 7 evaluates real images.
- **Source bias.** Training sources were screened to be sharp, clean and well exposed. Intentionally soft,
  dark (low-key), grainy or high-key photographs are likely to be flagged.
- **Block shuffle and block-structured damage** (recall 0.68). The compression and corruption heads can
  misattribute grid-aligned damage, because blockiness is a general 8-px grid measurement, not a JPEG detector.
- **Content confounders.** Smooth skies, water and studio backgrounds; horizons and facades; blue skies;
  fine texture. They move the corruption and noise measurements (`feature-extraction.md` §4.6). The
  corruption head fired on 2 % of clean test images and 8 % of clean validation images.
- **Combinations.** Recall falls as defects combine; noise is the most often missed in compound images.
- **Severity.** It is predicted by separate heads, and it is reliable for underexposure, compression and noise
  on this distribution. It is weak for blur (moderate-level recall 0.36) and overexposure (mild and moderate F1
  below 0.5). Levels are generator bands, not perceptual judgements, and their probabilities are not
  calibrated. The test figures come from a split used once before (§7.2). The quality class is learned
  directly; its errors are mostly DEGRADED ↔ DEFECTIVE.
- **Presence vs severity disagreement.** The models are independent, and they disagree on 0.2–1.7 % of test
  images per defect.
- **Calibrated confidence.** Calibration was evaluated on validation and confirmed on test (mean defect
  ECE ≈ 0.01; quality top-label ECE 0.019). This holds for the synthetic distribution only. On real images
  the probabilities are not calibrated until re-checked.
- **Untested parameter gaps.** The severity bands leave dead zones that the generator never samples; for
  example, JPEG quality 46–87 does not occur in the dataset (`ml/configs/dataset.toml`). Behaviour on such
  intermediate degradations is unknown.
- **Semantics.** The models do not see objects, scenes, faces, intent or aesthetics, only 60 statistics.

## 11. Open items for later phases

1. **Severity output: done** in the Phase 3 extension (§6, §7.2). Phase 4 must decide how the API reports a
   presence decision without severity, and the reverse. It must not present severity probabilities as
   calibrated.
2. **Out-of-distribution check and evidence ranges.** Implemented later from train feature ranges, with *k*
   chosen on validation (`calibration-and-reliability.md`, `explanations.md`).
3. **Per-prediction explanations.** Only global explanations exist. HistGradientBoosting has no built-in
   per-prediction contributions, and SHAP is not installed.
4. **Real-world evaluation** (Phase 7).

## 12. Training-design audit (train split only)

Source: `ml/reports/training_audit.md`, produced by `python -m ml.scripts.audit_training`. It reads the train
split only: no validation or test data. Each change below had a rule fixed before it ran. None was adopted.

**CV folds.**
- Folds: 921–932 samples, 60–62 photographers and 84–85 sources each.
- **0 photographers and 0 sources are shared** between any fold's train and held-out parts.
- Per-defect prevalence per fold is within ±0.019 of the train prevalence. Corruption is 0.088–0.091.
- Quality classes: 168–170 ACCEPTABLE / 341–344 DEGRADED / 411–418 DEFECTIVE per fold.

**Multi-label stratification** (all variants keep photographer grouping; ordinary random splitting was never
used).
- Stratifying on the 20 observed defect combinations cut the mean maximum relative prevalence deviation from
  0.054 to 0.011. It also raised the quality-share deviation from 0.002 to 0.010.
- That passed the first rule (halve the deviation), so its effect was measured. Largest change in pooled
  out-of-fold AP: 0.0024, below the 0.01 adoption margin. Some F1 thresholds moved by up to 0.18, which
  reflects how flat the F1 curve is near the optimum.
- Disclosure: this second-stage rule was added after the first screen, and before its outcome was known.
- Kept: stratify on overall quality.

**Class imbalance** (HistGradientBoosting #1, 5 folds × 6 heads).
- These are two separate questions:
  - Class weighting changes the training loss.
  - The per-defect thresholds, chosen on out-of-fold F1, set the operating point.
- Prevalence ranges from 0.089 (corruption) to 0.256 (noise).
- `class_weight="balanced"` changed mean pooled AP by +0.0003 (corruption 0.957 → 0.960). Mean fold recall at
  the chosen thresholds moved by at most 0.017 in either direction, and training took 4.8× longer (208 s vs 43 s).
- Rule: adopt only if mean pooled AP improves by more than 0.01. Kept: no class weights; thresholds handle
  the operating point.

**Final fit.**
- The frozen models are fitted on **train only**. Validation stays held out, because the calibrators, the
  thresholds and the choice between families are judged on it. Refitting on train + validation would leave
  them unchecked against the refitted models.
- Learning curve (out-of-fold mean pooled AP at 50 / 75 / 100 % of train photographers): 0.976 / 0.982 /
  0.984. The curve is flattening, so the expected gain from 21 % more data is small.
- Per the requirement, no change was made solely to increase the training sample count.
