# Test evaluation 2 (extension) — pixeliq-hist_gradient_boosting-20261205-1201ad5d

Evaluated 2026-12-05T20:13:23+00:00 with `python -m ml.scripts.evaluate_test` on the **frozen** release bundle (model.joblib SHA-256 `275dd294ccaf23cea633be7f288ea33a22b64f4a2c62b213981de835942030bb`, feature schema `4954989d7cd119f98bcc97225db1578d7b57703289958afe0629d945cbcf1119`). The models, thresholds and calibrators were frozen before the test split was loaded, and nothing was changed in response to these results.

**Disclosure: this test split had already been evaluated 1 time(s) before this evaluation.** This is not a first look at the test split.

| evaluation | date | model SHA-256 | kind | tasks | report |
|---|---|---|---|---|---|
| 1 | 2026-12-05T18:51:20+00:00 | 657ada74692f25b8… | first | defect_presence, quality | test_evaluation.json |

Declared reason: Phase 3 severity extension: six severity heads added to a bundle whose presence heads and quality classifier are unchanged (identical validation prediction hashes). The test split was used once before (evaluation 1, 2026-12-05) for the original presence and quality bundle; severity was not evaluated then. Severity model selection used train CV and validation only.

Earlier results were not used for any decision in this model: severity heads were selected on train cross-validation and validation only. The presence and quality results below were seen before for the earlier model and are therefore not fresh estimates; they are reported for completeness and consistency.

## 1. Test split

**Test**: 998 samples, 91 sources, 63 photographers.

|  | blur | underexposure | overexposure | noise | compression | corruption |
|---|---|---|---|---|---|---|
| positives | 257 | 186 | 159 | 243 | 244 | 89 |
| prevalence | 0.258 | 0.186 | 0.159 | 0.243 | 0.244 | 0.089 |

Severity counts (levels 0 / 1 / 2 / 3):

|  | blur | underexposure | overexposure | noise | compression | corruption |
|---|---|---|---|---|---|---|
| 0 / 1 / 2 / 3 | 741 / 70 / 87 / 100 | 812 / 52 / 68 / 66 | 839 / 33 / 57 / 69 | 755 / 62 / 93 / 88 | 754 / 58 / 92 / 94 | 909 / 39 / 27 / 23 |

Quality classes: ACCEPTABLE 182, DEGRADED 360, DEFECTIVE 456. Defects per sample: 0: 182, 1: 544, 2: 182, 3: 90.

## 2. Defect presence (frozen thresholds)

| defect | positives | prevalence | threshold | precision | recall | F1 | ROC-AUC | avg. precision | Brier | ECE | TN / FP / FN / TP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blur | 257 | 0.258 | 0.491 | 0.952 | 0.922 | 0.937 | 0.995 | 0.983 | 0.024 | 0.011 | 729 / 12 / 20 / 237 |
| underexposure | 186 | 0.186 | 0.439 | 0.979 | 0.984 | 0.981 | 1.000 | 0.998 | 0.007 | 0.008 | 808 / 4 / 3 / 183 |
| overexposure | 159 | 0.159 | 0.502 | 0.950 | 0.962 | 0.956 | 0.997 | 0.984 | 0.013 | 0.011 | 831 / 8 / 6 / 153 |
| noise | 243 | 0.243 | 0.446 | 0.953 | 0.914 | 0.933 | 0.994 | 0.979 | 0.025 | 0.015 | 744 / 11 / 21 / 222 |
| compression | 244 | 0.244 | 0.467 | 0.984 | 0.992 | 0.988 | 0.999 | 0.995 | 0.004 | 0.005 | 750 / 4 / 2 / 242 |
| corruption | 89 | 0.089 | 0.395 | 0.888 | 0.888 | 0.888 | 0.987 | 0.923 | 0.016 | 0.009 | 899 / 10 / 10 / 79 |

| macro F1 | micro F1 | weighted F1 | macro precision | macro recall | mean ROC-AUC | mean avg. precision | exact-match ratio | Hamming loss |
|---|---|---|---|---|---|---|---|---|
| 0.947 | 0.953 | 0.952 | 0.951 | 0.944 | 0.995 | 0.977 | 0.892 | 0.019 |

## 3. Severity (ordinal, 0-3)

Arg-max level vs true level (0 none, 1 mild, 2 moderate, 3 severe). Macro-MAE averages the MAE of each true level, so level 0 (75-90 % of samples) cannot hide errors on the others.

| defect | MAE | macro-MAE | MAE when present | QW kappa | accuracy | macro F1 | |error| = 0 / 1 / 2 / 3 |
|---|---|---|---|---|---|---|---|
| blur | 0.135 | 0.360 | 0.467 | 0.906 | 0.891 | 0.703 | 889 / 87 / 18 / 4 |
| underexposure | 0.032 | 0.106 | 0.134 | 0.974 | 0.972 | 0.903 | 970 / 24 / 4 / 0 |
| overexposure | 0.090 | 0.385 | 0.509 | 0.922 | 0.920 | 0.648 | 918 / 72 / 6 / 2 |
| noise | 0.076 | 0.187 | 0.247 | 0.922 | 0.953 | 0.896 | 951 / 25 / 15 / 7 |
| compression | 0.043 | 0.124 | 0.168 | 0.978 | 0.957 | 0.870 | 955 / 43 / 0 / 0 |
| corruption | 0.046 | 0.199 | 0.258 | 0.868 | 0.972 | 0.853 | 970 / 14 / 10 / 4 |

| mean MAE | mean macro-MAE | mean MAE when present | mean QW kappa | mean macro F1 |
|---|---|---|---|---|
| 0.070 | 0.227 | 0.297 | 0.928 | 0.812 |

Per-level precision / recall / F1 (support):

| defect | level 0 | level 1 | level 2 | level 3 |
|---|---|---|---|---|
| blur | 0.96 / 0.99 / 0.98 (741) | 0.67 / 0.61 / 0.64 (70) | 0.53 / 0.36 / 0.42 (87) | 0.73 / 0.82 / 0.77 (100) |
| underexposure | 0.99 / 1.00 / 0.99 (812) | 0.89 / 0.81 / 0.85 (52) | 0.81 / 0.87 / 0.84 (68) | 0.94 / 0.92 / 0.93 (66) |
| overexposure | 0.99 / 0.99 / 0.99 (839) | 0.44 / 0.55 / 0.49 (33) | 0.43 / 0.46 / 0.44 (57) | 0.73 / 0.62 / 0.67 (69) |
| noise | 0.97 / 0.99 / 0.98 (755) | 1.00 / 0.79 / 0.88 (62) | 0.84 / 0.83 / 0.83 (93) | 0.92 / 0.86 / 0.89 (88) |
| compression | 1.00 / 1.00 / 1.00 (754) | 0.72 / 0.86 / 0.79 (58) | 0.80 / 0.77 / 0.78 (92) | 0.95 / 0.87 / 0.91 (94) |
| corruption | 0.99 / 0.99 / 0.99 (909) | 0.91 / 0.74 / 0.82 (39) | 0.72 / 0.78 / 0.75 (27) | 0.81 / 0.91 / 0.86 (23) |

Confusion matrices (rows: true level 0-3, columns: predicted level 0-3):

*blur*: true 0: 733 2 5 1; true 1: 16 43 10 1; true 2: 10 17 31 29; true 3: 3 2 13 82

*underexposure*: true 0: 808 1 3 0; true 1: 4 42 6 0; true 2: 1 4 59 4; true 3: 0 0 5 61

*overexposure*: true 0: 831 7 1 0; true 1: 3 18 11 1; true 2: 2 14 26 15; true 3: 2 2 22 43

*noise*: true 0: 749 0 2 4; true 1: 9 49 4 0; true 2: 13 0 77 3; true 3: 3 0 9 76

*compression*: true 0: 752 2 0 0; true 1: 2 50 6 0; true 2: 0 17 71 4; true 3: 0 0 12 82

*corruption*: true 0: 899 0 7 3; true 1: 9 29 1 0; true 2: 2 2 21 2; true 3: 1 1 0 21

Presence head vs severity head (independent models): agreement on presence, and the two kinds of disagreement:

| defect | agreement | decision but severity 0 | severity >= 1 but no decision |
|---|---|---|---|
| blur | 0.983 | 15 | 2 |
| underexposure | 0.996 | 3 | 1 |
| overexposure | 0.995 | 3 | 2 |
| noise | 0.985 | 12 | 3 |
| compression | 0.998 | 2 | 0 |
| corruption | 0.990 | 6 | 4 |

## 4. Overall quality

| accuracy | macro precision | macro recall | macro F1 | weighted F1 | macro OvR ROC-AUC | log loss | Brier | top-label ECE |
|---|---|---|---|---|---|---|---|---|
| 0.907 | 0.911 | 0.916 | 0.914 | 0.907 | 0.979 | 0.251 | 0.143 | 0.019 |

| class | support | precision | recall | F1 | OvR ROC-AUC |
|---|---|---|---|---|---|
| ACCEPTABLE | 182 | 0.935 | 0.956 | 0.946 | 0.996 |
| DEGRADED | 360 | 0.881 | 0.903 | 0.892 | 0.974 |
| DEFECTIVE | 456 | 0.916 | 0.890 | 0.903 | 0.968 |

Confusion matrix (rows: true class, columns: predicted class):

| true \ predicted | ACCEPTABLE | DEGRADED | DEFECTIVE |
|---|---|---|---|
| ACCEPTABLE | 174 | 3 | 5 |
| DEGRADED | 3 | 325 | 32 |
| DEFECTIVE | 9 | 41 | 406 |

## 5. Per-operation behaviour

Rate at which each head predicts its defect, per degradation group. In brackets: the share of the group that truly has the defect. A high rate where the truth is 0 is a false-alarm pattern.

| group | n | blur | underexposure | overexposure | noise | compression | corruption |
|---|---|---|---|---|---|---|---|
| clean | 91 | 0.00 (0) | 0.00 (0) | 0.01 (0) | 0.00 (0) | 0.00 (0) | 0.02 (0) |
| benign | 91 | 0.00 (0) | 0.00 (0) | 0.07 (0) | 0.00 (0) | 0.00 (0) | 0.02 (0) |
| band_loss | 24 | 0.00 (0) | 0.04 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.96 (1) |
| block_shuffle | 22 | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.18 (0) | 0.68 (1) |
| channel_dropout | 16 | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.88 (1) |
| defocus_blur | 20 | 1.00 (1) | 0.05 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) |
| gaussian_blur | 34 | 1.00 (1) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (0) |
| gaussian_noise | 64 | 0.00 (0) | 0.00 (0) | 0.00 (0) | 1.00 (1) | 0.00 (0) | 0.00 (0) |
| jpeg_compression | 91 | 0.04 (0) | 0.00 (0) | 0.01 (0) | 0.11 (0) | 1.00 (1) | 0.01 (0) |
| jpeg_truncation | 27 | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 1.00 (1) |
| motion_blur | 37 | 0.86 (1) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) |
| overexpose | 91 | 0.00 (0) | 0.00 (0) | 0.98 (1) | 0.00 (0) | 0.00 (0) | 0.00 (0) |
| salt_pepper_noise | 27 | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.96 (1) | 0.00 (0) | 0.00 (0) |
| underexpose | 91 | 0.01 (0) | 1.00 (1) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (0) |
| pair | 182 | 0.52 (0.54) | 0.32 (0.32) | 0.18 (0.18) | 0.42 (0.46) | 0.48 (0.49) | 0.01 (0) |
| compound | 90 | 0.70 (0.74) | 0.40 (0.40) | 0.36 (0.39) | 0.63 (0.77) | 0.70 (0.70) | 0.00 (0) |

By number of true defects:

| true defects | n | exact match | micro recall | false-positive rate |
|---|---|---|---|---|
| 0 | 182 | 0.940 | undef. | 0.010 |
| 1 | 544 | 0.921 | 0.967 | 0.010 |
| 2 | 182 | 0.830 | 0.937 | 0.012 |
| 3 | 90 | 0.744 | 0.922 | 0.007 |

Quality accuracy by group:

| group | n | accuracy |
|---|---|---|
| band_loss | 24 | 1.000 |
| benign | 91 | 0.956 |
| block_shuffle | 22 | 0.591 |
| channel_dropout | 16 | 0.812 |
| clean | 91 | 0.956 |
| compound | 90 | 0.989 |
| defocus_blur | 20 | 0.900 |
| gaussian_blur | 34 | 0.971 |
| gaussian_noise | 64 | 1.000 |
| jpeg_compression | 91 | 0.857 |
| jpeg_truncation | 27 | 1.000 |
| motion_blur | 37 | 0.838 |
| overexpose | 91 | 0.758 |
| pair | 182 | 0.868 |
| salt_pepper_noise | 27 | 0.889 |
| underexpose | 91 | 0.989 |

## 6. Limitations

- **Synthetic labels.** Every label comes from a synthetic degradation of a curated, mostly well-exposed
  Wikimedia Commons photograph. Performance here does not establish accuracy on naturally occurring defects
  or production images.
- **Source bias.** Sources were screened to be sharp, clean and well exposed. Naturally dark, soft, noisy or
  heavily compressed photographs are under-represented and may be flagged as defective.
- **Content confounders.** Several measurements respond to ordinary content: smooth skies, water and studio
  backgrounds (uniform rows, constant blocks), horizons and facades (jump ratios), blue skies (dead channel),
  fine texture (global noise estimators). `docs/feature-extraction.md` §4.6.
- **Blockiness is not a JPEG detector.** It is an 8-px grid-boundary measurement that also responds to
  block shuffle, re-encoded truncated files and grid-aligned content. The per-operation table shows how the
  compression and corruption heads behave on each operation.
- **No semantic understanding.** The models see 60 pixel statistics. They do not recognise objects, scenes,
  intent (bokeh, low-key photography, film grain) or aesthetic quality.
- **Presence, severity and quality are separate models.** Severity heads are independent of the presence
  heads and can disagree with them (agreement is reported). The quality class is learned directly, not
  derived from the heads. Severity levels are generator bands (parameter ranges or measured damaged area),
  not perceptual judgements; band edges are sharp, so neighbouring-level errors are expected, and severity
  probabilities are not calibrated.
- **Selection optimism.** Validation took part in family, calibration and (indirectly) threshold decisions.
  Validation metrics are therefore optimistic; only the locked test evaluation is unbiased, and only for this
  synthetic distribution.

Severity heads: hist_gradient_boosting / multiclass.

Model version pixeliq-hist_gradient_boosting-20261205-1201ad5d; defect model hist_gradient_boosting (calibration isotonic); quality model hist_gradient_boosting (calibration sigmoid).
