# Final test evaluation — pixeliq-hist_gradient_boosting+hist_gradient_boosting-20261205-e54bc059

Evaluated 2026-12-05T18:51:20+00:00 with `python -m ml.scripts.evaluate_test` on the **frozen** release bundle (model.joblib SHA-256 `657ada74692f25b8f2950c12fb72d8bc887a9a8cf237e933ac00cc9db9023c52`). Evaluation number 1: the model, thresholds and calibrators were frozen before the test split was loaded. Nothing was changed in response to these results.

These are the only unbiased estimates in this project, and they hold only for the synthetic test distribution (see Limitations).

## 1. Test split

**Test**: 998 samples, 91 sources, 63 photographers.

|  | blur | underexposure | overexposure | noise | compression | corruption |
|---|---|---|---|---|---|---|
| positives | 257 | 186 | 159 | 243 | 244 | 89 |
| prevalence | 0.258 | 0.186 | 0.159 | 0.243 | 0.244 | 0.089 |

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

## 3. Overall quality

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

## 4. Per-operation behaviour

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

## 5. Limitations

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
- **Severity is not predicted.** The defect heads predict presence only. The quality class is predicted by a
  separate classifier, not derived from the six heads.
- **Selection optimism.** Validation took part in family, calibration and (indirectly) threshold decisions.
  Validation metrics are therefore optimistic; only the locked test evaluation is unbiased, and only for this
  synthetic distribution.

Model version pixeliq-hist_gradient_boosting+hist_gradient_boosting-20261205-e54bc059; defect model hist_gradient_boosting (calibration isotonic); quality model hist_gradient_boosting (calibration sigmoid).
