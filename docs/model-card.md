# PIXELIQ — Model card

| | |
|---|---|
| Developed and maintained by | Balaka Mohhet |
| Model version | `pixeliq-hist_gradient_boosting-20261205-1201ad5d` |
| Artifact | `ml/artifacts/release/model.joblib`, SHA-256 `275dd294ccaf23cea633be7f288ea33a22b64f4a2c62b213981de835942030bb` (verified at every start-up) |
| Inputs | 60 hand-designed measurements of the image (feature schema 1.0.0, fingerprint `4954989d…1119`, `docs/feature-extraction.md`) |
| Outputs | per defect: presence probability (calibrated) and severity level 0–3 (uncalibrated scores); overall quality class (calibrated) |
| Family | scikit-learn `HistGradientBoostingClassifier`, chosen over logistic regression and random forest on validation macro F1 (`ml/reports/model_selection.md`) |
| Served by | `GET /api/v1/model` returns this information live (`docs/api-contract.md` §6) |

## 1. Intended use

- Screening photographs for six technical defects: blur, underexposure, overexposure, noise, compression
  artifacts and corruption. Also a three-level overall quality class and a 0–100 score
  (= 100 × P(ACCEPTABLE) + 50 × P(DEGRADED), the expected class; the 50 is a chosen spacing, decision #37).
- Decision support with a person in the loop: every output comes with its source, its calibration status,
  evidence, sensitivity and known limitations.

**Not intended for:** judging aesthetics or content; medical, forensic or legal decisions; automatically
deleting or rejecting images without review; images unlike ordinary photographs (scans, screenshots,
drawings, microscopy, satellite images).

## 2. Architecture

Six presence heads (each with an isotonic calibrator and a frozen threshold chosen for maximum F1 on train
out-of-fold probabilities), six severity heads (multiclass, uncalibrated arg-max), and one three-class quality
classifier (sigmoid calibration). All heads read the same 60 features and are **independent**: presence and
severity can disagree, and both outputs are then shown with a disagreement notice. Nothing reconciles them
(`docs/architecture.md`).

**From an upload to an answer.** Decode strictly → canonical RGB with the long side at most 1024 px (never
upscaled) → 60 measurements, global and per tile (`ml/features/`) → each presence head gives a probability,
its isotonic calibrator maps it, and the frozen threshold turns it into *detected* → each severity head gives
a level → the quality classifier gives three calibrated class probabilities, and the 0–100 score is their
expected value → the reliability rule compares the 60 measurements with their training ranges. Training used
the same feature code on the train split only (`docs/model-training.md` §1–5).

### 2a. Why gradient-boosted trees

| Reason | Evidence |
|---|---|
| Best validation result of the candidates, under the same grouped selection | presence macro F1: dummy 0.324, logistic regression 0.899, random forest 0.924, HistGradientBoosting 0.942 (`ml/reports/model_selection.md` §4) |
| The inputs are 60 hand-designed measurements on very different scales (variances, ratios, fractions); trees split on thresholds and need no scaling | logistic regression needed a signed log1p and a standard scaler and still trails by 0.043 macro F1 |
| Defects interact (noise and JPEG blockiness, exposure and clipping); trees model interactions without hand-made cross terms | per-group results with pairs and compounds, `model_selection.md` §7 |
| Small and deterministic | 6.9 MB for the six presence heads against 139.6 MB for ExtraTrees, which was also less accurate (`ml/reports/model_family_experiment.md`); identical probabilities with 1, 2, 4 and 8 threads (`docs/model-training.md` §4) and across fresh processes (`ml/reports/robustness.md` §5) |
| No new dependency | part of scikit-learn; XGBoost and SHAP were not added |

A convolutional network was not used as the model, for reasons fixed before training: CPU-only deployment, a few thousand synthetic samples, the time budget, and the
requirement to explain each finding with named image measurements. No CNN baseline was trained, so no
accuracy comparison with one exists.

### 2b. Uncertainty and unfamiliar input

| Output | What its number means | What it does not mean |
|---|---|---|
| Presence probability | calibrated on train out-of-fold predictions; ECE 0.004–0.012 on validation and 0.005–0.015 on test | a guarantee; calibration holds for the synthetic distribution only |
| Severity level | the arg-max of an uncalibrated score, shown as a level | a probability |
| Quality probabilities and score | calibrated three-class probabilities; the score is their expected value with a chosen weight | an accuracy or a percentage of quality |
| Reliability status | a rule: `out_of_distribution` when at least 10 of the 60 measurements leave their training range, `limited` for input conditions training never had (small images, unusual aspect ratios, grayscale, transparency, JPEG quality between the training bands) | a probability, or proof that an image is in-distribution: haze, colour casts and WebP were reported `supported` in the stress test |

Uncertain decisions are visible: a probability within ±0.10 of its threshold is counted as *uncertain* in the
failure gallery (`ml/reports/failure_gallery.md`), and the interface shows each probability against its
threshold. How the model behaves when an image is rotated, mirrored, downscaled or cropped, and why
horizontal and vertical motion blur are detected less often than diagonal blur, is measured in
`ml/reports/robustness.md`.

## 3. Training data

- 603 source photographs from Wikimedia Commons "Quality images", all openly licensed (CC BY / CC BY-SA
  variants, CC0, public domain; `ml/reports/dataset_card.md`).
- Each source yields 11 variants: clean, benign processing, single defects, pairs, a corruption and a
  compound. Labels come from the generator's parameters, in bands with a deliberate gap between "none" and
  "mild" (`docs/dataset-engineering.md` §5).
- Splits by photographer group: train 422 sources / 4628 samples, validation 90 / 989, test 91 / 998. The
  model was fit on train only. Validation was used for selection and calibrator choice.
- Skew: well-exposed, sharp, carefully composed photographs; low-key, high-key and monochrome scenes are
  under-represented as clean references.

## 4. Evaluation (synthetic test split, frozen model, `ml/reports/test_evaluation_2.md`)

The test split had been evaluated once before, for an earlier bundle with the same presence and quality heads,
and the report says so. Nothing was changed after either evaluation.

| Output | Result |
|---|---|
| Presence (6 heads) | F1 0.888 (corruption) to 0.988 (compression); ROC-AUC 0.987–1.000; ECE 0.005–0.015 |
| Severity (6 heads) | macro-MAE 0.106 (underexposure) to 0.385 (overexposure); quadratic-weighted κ 0.868–0.978 |
| Overall quality | accuracy 0.907, macro F1 0.914, top-label ECE 0.019 |

**Independent evaluation** (`ml/reports/live_evaluation.md`, LIVE Image Quality Assessment Database
Release 2, UT Austin; 808 images of 29 unseen scenes, human DMOS scores; run once, nothing tuned; all images
below the training resolution and marked `limited`):

| Head (LIVE distortion) | Precision | Recall | F1 |
|---|---|---|---|
| noise (white noise) | 0.973 | 0.979 | 0.976 |
| blur (Gaussian blur) | 0.977 | 0.883 | 0.927 |
| compression (JPEG) | 1.000 | 0.811 | 0.896 |

Misses are the least visible distortions: every blur miss lies between the training's *none* and *mild*
bands (σ 0.4–1.0 px). The quality score agrees with human ranking for JPEG and noise (Spearman ρ −0.86,
−0.90 within type) but not for blur (−0.37). JPEG 2000 is mostly not recognised. LIVE's distortions are
software-made, so this is independent evidence, not real-camera accuracy.

Error patterns on validation: `docs/explanations.md` §3. Behaviour under distribution shift:
`docs/calibration-and-reliability.md`.

## 5. Limitations

- **Real-world accuracy has not been measured.** The test split and the independent LIVE evaluation both
  use software-made distortions. A protocol and script for real photographs are ready
  (`docs/real-world-evaluation.md`), but no labelled real images exist yet.
- **Calibration holds for the synthetic distribution only.** A probability of 0.97 is not certainty and may be
  far off for real photographs.
- **Severity scores are not calibrated.** Read them as a ranking of levels. Blur and overexposure severity are
  weak (moderate blur recognised as moderate in 36 % of test cases).
- **The reliability status misses unfamiliar degradations.** Haze, colour casts, vignetting, gamma changes and
  WebP compression were reported `supported` in the stress test. JPEG files compressed at quality 46–87, which
  training never contained, are marked `limited` from their quantisation tables (decision #38); a JPEG
  re-saved as PNG is not recognised.
- **Narrow responses.** Gaussian blur at σ 0.8 px, below the mildest training band, is already detected on
  98 % of images. Noise is often missed when JPEG compression is also present.
- **The score follows PIXELIQ's label rule, not human perception.** Blur stays DEGRADED until σ 3.5 px, so on
  LIVE the score barely separates mild from strong blur that people rate very differently. Overexposure also
  fires on bright, partly clipped skies in good photographs (4 of 29 LIVE references).
- **Unknown codecs.** JPEG 2000 artefacts (blur and ringing without 8×8 blocks) are mostly not recognised
  (`ml/reports/live_evaluation.md` §3).
- **Orientation and size.** Rotated a quarter turn, row-wise corruption (band loss, truncation fills) is
  almost never detected, because the corruption measurements read rows; half turns and mirroring change
  nothing. Images below the 1024 px training size get more false positives and are marked `limited`
  (`ml/reports/robustness.md`).
- **No learned localisation.** The model sees whole-image measurements. Regional maps are measurements; on
  synthetic local defects they point at the damaged tile in 61–100 % of images, while their flags catch only
  0–42 % (`docs/regional-maps.md` §3a). Real local defects were not measured.

## 6. Ethical and privacy notes

- Uploaded images are analysed in memory and never stored; only the results and an image hash are kept.
- The service has no authentication. Deploy it only on trusted networks or behind an authenticating proxy
  (`docs/deployment.md`).
- Training sources keep their licences and attributions in the dataset manifests.
