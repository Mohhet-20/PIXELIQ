# PIXELIQ — How the model was evaluated

Developed and maintained by **Balaka Mohhet**. One page that lists every evaluation of the frozen model:
which data it used, what role that data played, and its headline result. Each figure is copied from a
generated report, which is linked. Details stay in those reports and in
[model-training.md](model-training.md); this page does not repeat their tables.

**Two kinds of labelled evidence exist, and they are never combined.** PIXELIQ's own synthetic splits (§2–4),
and an independent third-party benchmark with human quality scores, the LIVE database (§5). Both use
distortions applied by software; accuracy on real camera defects has not been measured (§7).

## 1. The data and its roles

| Split | Sources (photographer groups) | Images | Role |
|---|---|---|---|
| train | 422 (305) | 4 628 | fitting, grouped 5-fold cross-validation, thresholds, calibrators |
| validation | 90 (61) | 989 | choosing the model family and calibration; every exploratory experiment below |
| test (locked) | 91 (63) | 998 | final evaluation only; used twice, each use logged in `ml/reports/test_evaluations.jsonl` |
| LIVE Release 2 (third party) | 29 scenes | 808 | independent evaluation, run once with the frozen model; never used for training, selection or tuning; not redistributed |

Splits are by photographer, so no photographer's images appear in two splits
([dataset-engineering.md](dataset-engineering.md)). Every label is known by construction from the generator's
parameters. Validation took part in selection, so validation figures are slightly optimistic; the test split
did not.

## 2. Final result: locked test split

[`ml/reports/test_evaluation_2.md`](../ml/reports/test_evaluation_2.md). The table is in the
[README](../README.md#model-and-evaluation) and the [model card](model-card.md) §4.

- Presence: F1 0.888 (corruption) to 0.988 (compression); ROC-AUC 0.987–1.000; ECE 0.005–0.015.
- Severity (uncalibrated levels): quadratic-weighted κ 0.868–0.978; macro-MAE 0.106–0.385; weakest at *mild*.
- Overall quality, three classes: accuracy 0.907, macro F1 0.914, top-label ECE 0.019.
- The split had been evaluated once before, for an earlier bundle with the same presence and quality heads;
  the report says so, and nothing was changed after either evaluation.

## 3. Selection evidence (train cross-validation and validation)

| Question | Answer | Report |
|---|---|---|
| Which model family? | validation presence macro F1: dummy 0.324, logistic regression 0.899, random forest 0.924, HistGradientBoosting 0.942 | [model_selection.md](../ml/reports/model_selection.md) §4 |
| Which calibration? | isotonic: validation mean ECE 0.018 uncalibrated → 0.008 | same, §4 |
| Does learning beat hand rules? | validation presence macro F1 0.767 (one measurement per defect) → 0.942 | [rule_baseline.md](../ml/reports/rule_baseline.md) |
| Would another family do better? | ExtraTrees 0.918 presence macro F1 with a 20× larger model; Isolation Forest any-defect ROC-AUC 0.898 against 0.993 | [model_family_experiment.md](../ml/reports/model_family_experiment.md) (no change made) |
| How does it do per degradation and with several defects? | exact-match rate 0.906 with no defect, 0.929 with one, 0.811 with two, 0.667 with three | [model_selection.md](../ml/reports/model_selection.md) §7 |
| What does the 0–100 score mean? | the expected class, 100 × P(ACCEPTABLE) + 50 × P(DEGRADED) | [quality_score.md](../ml/reports/quality_score.md) |

## 4. Exploratory experiments on validation images

None of these changed the model, a threshold or the calibration. Each uses validation images only, through
the deployed `Analyzer`, and each report states it is not human-labelled real-world accuracy.

| Experiment | What changes | Headline | Report |
|---|---|---|---|
| Failure gallery | nothing; every validation error listed with its evidence | weakest heads: corruption precision 0.854, noise recall 0.881 | [failure_gallery.md](../ml/reports/failure_gallery.md) |
| Distribution shift | JPEG qualities and strengths between the training bands; degradations with no head | Gaussian blur σ 0.8 detected on 98 %; JPEG q70 compression on 34 %; haze, colour cast and WebP stay `supported` | [stress_test.md](../ml/reports/stress_test.md) |
| JPEG between the bands | real JPEG uploads at qualities 46–87 | quantisation tables read exactly for libjpeg files; such uploads marked `limited` | [jpeg_reliability.md](../ml/reports/jpeg_reliability.md) |
| Blur direction, saturation | motion blur at 0°, 45°, 90°; saturation ×1.4–×2.5 | 5 px blur detected on 46 % horizontal, 89 % diagonal, 44 % vertical; saturation ×1.8 gives corruption false positives on 59 % | [readiness_audit.md](../ml/reports/readiness_audit.md) |
| Robustness | rotation, mirroring, downscaling, cropping; blur direction at the feature level; repeatability | macro F1 0.942 unchanged after a half turn or a mirror; **0.884 after a quarter turn**, because corruption F1 falls 0.886 → 0.547 (band loss 27/28 → 1/28, JPEG truncation 17/17 → 0/17: the corruption measurements are row-based). No-defect images downscaled to 256 px: any-defect false positives 9 % → 21 %, all marked `limited`. Isotropic sharpness measurements explain the blur-direction gap. 60/60 repeated analyses bit-identical | [robustness.md](../ml/reports/robustness.md) |
| Localisation | synthetic local patches | maps point at the damaged tile in 61–100 % of images, flags catch 0–42 % | [localization.md](../ml/reports/localization.md), [regional-maps.md](regional-maps.md) §3a |

## 5. Independent evaluation: LIVE Image Quality Assessment Database, Release 2

[`ml/reports/live_evaluation.md`](../ml/reports/live_evaluation.md), from
`backend/scripts/live_evaluation.py`. 29 reference photographs (Kodak PhotoCD and Visual Delights) and 779
versions distorted by the LIVE team at UT Austin, each with a human Difference Mean Opinion Score (DMOS, 20–29
observers). **Provenance and licence:** Copyright The University of Texas at Austin; use is permitted with
the copyright notice and the citation *H. R. Sheikh, Z. Wang, L. Cormack and A. C. Bovik, "LIVE Image
Quality Assessment Database Release 2", http://live.ece.utexas.edu/research/quality*. Nine photographs may
not be used outside the database without Visual Delights' permission. The images are kept outside the
repository and are not redistributed. The committed report holds, per image, only the file name, scene
and PIXELIQ's outputs; LIVE's per-image DMOS values and distortion parameters are left out, and DMOS
appears only in aggregate (bands and rank correlations).

How it was used:
- The plan (label mapping, comparability, DMOS bands, metrics, cluster bootstrap over scenes) was fixed in
  the script before the first run; nothing was tuned. No LIVE reference resembles any PIXELIQ source
  photograph (closest difference hash 77 of 256 bits; the closest-looking pair was inspected).
- Labels are the **distortion type known by construction**, not defect annotations. White noise, Gaussian
  blur and JPEG map directly to the noise, blur and compression heads; JPEG 2000 and JPEG 2000 with
  transmission errors only partially, so they are described, not scored; exposure has no counterpart.
- Every LIVE image is smaller than the 1024 px training size, so the service marks all of them `limited`.

| Head (LIVE folder) | Precision | Recall | F1 | Synthetic test F1 |
|---|---|---|---|---|
| noise (white noise) | 0.973 (0.940–1.000) | 0.979 (0.959–1.000) | 0.976 (0.956–0.993) | 0.933 |
| blur (Gaussian blur) | 0.977 (0.942–1.000) | 0.883 (0.848–0.917) | 0.927 (0.906–0.949) | 0.937 |
| compression (JPEG) | 1.000 (1.000–1.000) | 0.811 (0.762–0.860) | 0.896 (0.865–0.924) | 0.988 |

95 % intervals from a bootstrap over the 29 scenes. The columns are side by side, not comparable one to one:
the negatives differ.

What it shows:
- **Misses are the least visible distortions.** Recall is 97–100 % for every head once DMOS ≥ 30; below 30
  it is 91 % (noise), 52 % (blur) and 30 % (compression). All 17 blur misses have σ between 0.4 and 1.0 px,
  the gap the training generator left between *none* and *mild*; inside the trained bands blur recall is
  88/88.
- **Specificity holds across distortions:** at most 4 of 175 JPEG images trigger the noise head and 3 the
  blur head; no reference photograph triggers a noise, blur or compression detection.
- **Ranking agrees with people within a distortion type:** Spearman ρ between the quality score and DMOS
  −0.86 (JPEG) and −0.90 (noise), and +0.88 / +0.84 / +0.77 between the matched severity level and DMOS
  (JPEG / noise / blur). For blur the quality score ranks poorly (ρ −0.37): by PIXELIQ's own label rule blur
  is DEGRADED until σ 3.5 px, which most LIVE blur never reaches, so the score stays near 50 while people
  rate the images progressively worse.
- **Weak spots:** JPEG 2000 is mostly not recognised (compression 0 %, blur 10 % of images); overexposure
  fires on 4 of 29 references (bright, partly clipped skies; up to 50 % clipped highlights) and on 24 of 145
  noise images (15 of them at noise so strong that half the pixels clip).

## 6. Behaviour on real photographs (unlabelled)

58 local phone photographs were posted to a real server ([real_world_inference.md](../ml/reports/real_world_inference.md)):
all were analysed, history returned the same results, EXIF-rotated copies gave identical predictions, and the
median server time was 1118 ms on one machine. Without labels this measures behaviour, not accuracy.

## 7. What has not been measured

- **Accuracy on real camera defects.** LIVE's distortions are applied by software, like PIXELIQ's own; real
  camera blur, sensor noise and exposure errors need human labels on real photographs. The protocol and
  annotation tool are ready ([real-world-evaluation.md](real-world-evaluation.md)).
- **Exposure, corruption and multi-defect images outside PIXELIQ's own generator.** LIVE has none.
- **Calibration on real photographs.** Calibration is shown for the synthetic distribution only.
- **Other cameras, scenes and degradations.** Training sources are curated, well-exposed photographs;
  low-key, high-key and monochrome scenes are under-represented.
- **A convolutional baseline.** None was trained ([model-card.md](model-card.md) §2a).
