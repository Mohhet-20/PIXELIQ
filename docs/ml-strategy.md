# PIXELIQ — ML Strategy

Status: design plan written before implementation, kept as a record · Features implemented in Phase 2 · Training and evaluation implemented in Phase 3.
**What was actually built in Phase 3, and where it differs from this plan, is in `model-training.md`.**
The main differences:
- Phase 3 trains binary presence heads plus a direct 3-class quality classifier. Severity heads were added
  in the Phase 3 extension as separate models, not as one ordinal head that also gives presence
  (`model-training.md` §1, §6).
- Cross-validation is grouped by photographer (`group_id`), not by `source_id`.
- Calibrators are fitted on train out-of-fold probabilities and chosen on validation.
- The candidates are Dummy, logistic regression, random forest and HistGradientBoosting. XGBoost was
  not built; the hand-rule baseline B0 was added later as a separate report (§6b of `model-training.md`).

## 1. Approach

Hybrid system: **engineered computer-vision features** (deterministic, interpretable measurements) feed
**supervised classifiers** trained on systematically degraded images. Rule-based logic is used only where it is
the honest tool (file integrity, regional "potential defect" flags, score aggregation) and is always labelled as
such.

Why not a CNN as the primary model: CPU-only deployment, a few thousand synthetic samples, a 48-hour budget,
and the requirement to explain each finding with image statistics. A small CNN baseline is a stretch goal for
comparison only.

## 2. Problem formulation and defect scope

Six independent **ordinal classification** heads, one per defect `d`:

`y_d ∈ {0: none, 1: mild, 2: moderate, 3: severe}`

| Head | Meaning | Source of truth for labels |
|---|---|---|
| `blur` | insufficient sharpness (Gaussian, motion, defocus) | generation parameters |
| `underexposure` | too dark, shadow detail lost | generation parameters |
| `overexposure` | too bright, highlights clipped | generation parameters |
| `noise` | sensor-like random noise | generation parameters |
| `compression` | JPEG blocking/ringing | generation parameters |
| `corruption` | structural data damage (truncation, scrambled blocks, lost bands/channels) — *not* strong blur/exposure/noise | measured damaged area of the generated sample |

**"Potential visual defects"** — scoped precisely and *not* ML-predicted:

- localized highlight clipping / shadow crushing (per-tile clipped-pixel ratios on a 4×4 grid),
- localized blur (tiles far below the image's own sharpness distribution, reported as "possible", because
  intentional bokeh looks the same),
- color cast (gray-world channel imbalance),
- low global contrast.

PIXELIQ does **not** claim semantic defect recognition (objects, scratches, stains, faces). That would need a
labelled real-world defect dataset that this project does not have.

## 3. Features (implemented in Phase 2 — final set chosen by evidence in Phase 3)

Computed by `ml.features` (schema `1.0.0`, 60 features) and shared by training and serving. Scale-dependent
features use the canonical analysis image (long side ≤ 1024 px). Every feature's definition, unit and
limitation is in [`feature-extraction.md`](feature-extraction.md); a summary:

| Family | Implemented features |
|---|---|
| Sharpness (12) | Laplacian variance (raw and contrast-normalised); Tenengrad; gradient p50/p90/p99; Canny edge density; high-frequency spectral energy ratio; full/half-scale Laplacian ratio; 4×4 tile Laplacian variance max/median/min |
| Exposure, histogram, regional (21) | Y' mean, median, p1/p5/p25/p75/p95/p99; dark/bright fractions; per-channel shadow/highlight clipping; linear-light log-average key (EV); histogram entropy, skewness, occupied levels; 4×4 tile mean min/max/std; tile-max highlight and shadow clipping |
| Contrast (5) | RMS; p5–p95 and p1–p99 ranges; robust Michelson; mean 7×7 local standard deviation |
| Noise (6) | Immerkær σ (global, flattest-cell p10, cell median); MAD of median residual in low-gradient pixels; impulse fraction; chroma flat-cell σ |
| Compression (3) | Phase-invariant 8-px blockiness, horizontal/vertical/mean, pixel-derived only (no container metadata; see `dataset-engineering.md` §5.3). This is a general 8-px grid-boundary indicator: it also responds to block shuffle, truncated re-encoded files and grid-aligned content (`feature-extraction.md` §4.5), so Phase 3 reports results per degradation operation. Ringing is not measured |
| Corruption (9) | uniform rows (all / mid-tone); longest uniform run; constant 8×8 blocks (all / mid-tone); row and column jump ratios; row-activity jump ratio; dead-channel fraction |
| Colour (4) | HSV saturation mean/std; Hasler–Süsstrunk colourfulness; gray-world colour cast |

Changes from the Phase 0 candidate list: fixed clip levels (≤ 2 / ≥ 253 per channel) replace "≤ 10 / ≥ 245"
and "exactly 0 / 255"; uniform 8×8 blocks replace 16×16; the "channel correlation anomaly" candidate became the
better-defined dead-channel fraction; constant-column fractions were not added (decoders fill missing data
row-wise; column damage is covered by the column jump ratio).

**Feature selection protocol (train split only):**
1. Remove near-constant features.
2. Spearman correlation clustering; within clusters with |ρ| > 0.95 keep the most interpretable member.
3. Permutation importance on validation for the candidate model; drop features with importance
   indistinguishable from zero across 5 repeats, *only if* validation performance does not drop.
4. Record the final list and the evidence in `ml/reports/feature_selection.md`.

## 4. Candidate models

| ID | Model | Purpose |
|---|---|---|
| B0 | **Threshold baseline**: one feature per defect with severity cut-points tuned on train | Shows what ML adds over hand rules. Reported, never deployed as "the ML model". |
| M1 | Logistic regression (standardized, multinomial per head) | Linear reference. |
| M2 | Random Forest | Robust non-linear baseline. |
| M3 | XGBoost (`hist`) | Gradient boosting candidate; native per-prediction SHAP contributions (`pred_contribs`). |
| M4 | HistGradientBoosting (scikit-learn) | Boosting fallback if XGBoost/scikit-learn compatibility breaks. |

*Implemented (Phase 3):* Dummy (prior), logistic regression, random forest, HistGradientBoosting. XGBoost is
not installed and was not added. B0 was built after Phase 3 as a separate report (`ml/scripts/rule_baseline.py`,
`model-training.md` §6b); it fits on train and is scored on validation only. See `model-training.md` §4.

Each candidate is trained as six per-defect classifiers (one per head), sharing the feature set.
Hyper-parameters: small random/grid search on train with group-aware CV (`GroupKFold` by `source_id`), scored
on the validation split. Search spaces live in `ml/configs/training.toml`.

## 5. Model selection

- Primary metric: **mean over heads of macro-F1 of defect presence** (none vs. any severity) on validation.
- Secondary: **quadratic-weighted Cohen's κ** of severity (ordinal agreement); per-head macro-F1 on severity.
- Tie-break (within 0.01 primary): better calibration (lower Brier score), then lower latency, then simpler
  model.
- The chosen model and the full comparison table are written to `ml/reports/model_selection.md` by script.
  The test split is untouched until selection is final.

## 6. Evaluation (Phase 3, reported in `ml/reports/`)

On the synthetic test split, once, with the selected model:

- Per-head confusion matrices (4×4) and presence precision / recall / F1 / ROC-AUC.
- Quadratic κ per head.
- Calibration: reliability diagrams, Expected Calibration Error, Brier score — before and after calibration.
- Per-operation breakdown (e.g., motion vs. Gaussian blur; Gaussian vs. salt-and-pepper noise) to expose blind
  spots.
- Combination analysis: performance on single-defect vs. two-defect samples.
- Score behaviour: monotonicity of the quality score as severity increases for each degradation type.

On the real-world set, once: presence precision/recall per defect against frozen manual labels; if MOS data is
used, Spearman/Pearson correlation of score vs. MOS. Confidence intervals by bootstrap (small n is stated).

All numbers come from `ml/scripts/evaluate.py` and are reproducible with one command.

## 7. Calibration

*Implemented (Phase 3):* calibrators are fitted on train out-of-fold probabilities; validation chooses none /
sigmoid / isotonic by Brier score. Validation and test ECE are reported (`model-training.md` §5–7).

Tree ensembles are not calibrated by default. Calibrate each head on the validation split
(`CalibratedClassifierCV` with `cv="prefit"`-equivalent / `FrozenEstimator`, sigmoid vs. isotonic chosen by
validation Brier score with group-aware CV to avoid fitting and assessing on the same data). Report ECE before
and after.

## 8. Confidence and uncertainty policy

- `confidence` is reported **only for ML heads** and equals the calibrated probability of the reported outcome:
  - if a defect is reported: `P(severity ≥ mild)`; the severity shown is the arg-max over severity levels;
  - for a "not detected" head: `P(none)`.

  *As implemented (Phase 3):* presence and severity are separate heads. The calibrated presence probability
  is the one that can play the role of `P(severity ≥ mild)`. The severity heads' probabilities are not
  calibrated, and the two heads can disagree. Phase 4 must define how the API reports that
  (`model-training.md` §9).
- A head is flagged `uncertain` when its probability of the reported outcome is below a threshold chosen on
  validation (initial value 0.60), or when the image is out of distribution.
- **Out-of-distribution check**: per-feature 0.5–99.5 percentile ranges from the training set; if more than
  *k* features (chosen on validation) fall outside, `reliability.in_distribution = false` and the UI warns
  that results may be unreliable. Optional upgrade: IsolationForest on the feature space.
  *As implemented (Phase 4):* `reliability.status` is `out_of_distribution` when **k or more** of the 60
  features fall outside their training 0.5–99.5 % range. k = 10 is the smallest value that flags ≤ 1 % of the
  validation split (observed 0.81 %). Input conditions can make the status `limited`. There is no per-head
  `uncertain` flag; the presence probabilities, thresholds and disagreement notices are shown instead. The
  rule is not a probability, and how well it catches wrong predictions has not been measured: no labelled
  out-of-distribution set exists. IsolationForest was not built (`docs/architecture.md` §6, decision #24).
- Measurements, rules, integrity results and the aggregate score never carry a confidence value.

## 9. Explainability

- **Global**: permutation importance per head (validation), plus model-native importance; plotted in reports.
- **Per prediction**:
  - XGBoost: exact TreeSHAP contributions via `Booster.predict(..., pred_contribs=True)` — no extra dependency.
  - Random Forest / others: `shap.TreeExplainer` if the optional `shap` extra is installed; otherwise
    fall back to "evidence" only.
- **Evidence**: for each reported issue, the 2–4 most relevant measurements with the clean-image reference
  range (train-split clean samples, p5–p95) and the direction of deviation. Evidence is always available
  regardless of model type.
- Explanation text is templated from contributions + evidence; it never states anything that is not in the
  numbers.

## 10. Quality score and label (aggregate, rule-based, versioned)

> **Not implemented (Phase 4, `architecture.md` decision #19).** The weights below were never validated
> against a ground-truth score, and Phase 3 trained a calibrated 3-class quality classifier instead. The
> application reports that classifier's class and probabilities. The weighted score below was never built;
> the 0–100 score the application shows is the classifier's expected class, 100 × P(ACCEPTABLE) + 50 ×
> P(DEGRADED) (decision #37, replacing #30's 100 × P(ACCEPTABLE)); it uses no defect weights. The plan is kept for the record.

The dataset defines a ground-truth **overall class** per sample (ACCEPTABLE / DEGRADED / DEFECTIVE; rules in
`dataset-engineering.md` §6). The quality label shown to users must be evaluated against that class: the score
bands below are checked for agreement with it in Phase 3, and are adjusted if they disagree, on validation data only.

For each head, expected normalized severity `s_d = Σ_k P(k) · k / 3 ∈ [0, 1]`.

`score = 100 · Π_d (1 − w_d · s_d)`

Initial weights `w`: corruption 1.0, blur 0.70, underexposure 0.55, overexposure 0.60, noise 0.45,
compression 0.40. Integrity failure (truncated file) caps the score at 25.

| Score | Label |
|---|---|
| 85–100 | Excellent |
| 70–84 | Good |
| 50–69 | Fair |
| 25–49 | Poor |
| 0–24 | Unusable |

The weights are engineering choices, documented as such. They are checked (not fitted) for: monotonic decrease
with severity on synthetic data, and rank correlation with MOS where available. `SCORING_VERSION` is stored with
each analysis.

## 11. Model bundle format

```
ml/artifacts/release/
  metadata.json          # model_version, algorithm, created_at, training config sha, dataset manifest sha,
                         # feature schema version + ordered feature names + hash, label schema,
                         # calibration method, thresholds, validation/test metrics, library versions, file sha256s
  model.json | model.joblib
  calibrators.joblib
  feature_ranges.json    # OOD bounds + clean reference ranges for evidence
```

`model_version` format: `pixeliq-<algorithm>-<YYYYMMDD>-<short config hash>`.

## 12. What will not be claimed

- That synthetic test accuracy equals real-world accuracy.
- Semantic or object-level defect detection.
- Perceptual quality prediction beyond what the MOS correlation (if run) shows.
- Confidence values for anything that is not a calibrated model output.
