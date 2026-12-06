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

Error patterns on validation: `docs/explanations.md` §3. Behaviour under distribution shift:
`docs/calibration-and-reliability.md`.

## 5. Limitations

- **Real-world accuracy has not been measured.** All figures are on synthetic degradations of curated
  photographs. A protocol and script are ready (`docs/real-world-evaluation.md`), but no labelled real images
  exist yet.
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
- **No learned localisation.** The model sees whole-image measurements. Regional maps are measurements; on
  synthetic local defects they point at the damaged tile in 61–100 % of images, while their flags catch only
  0–42 % (`docs/regional-maps.md` §3a). Real local defects were not measured.

## 6. Ethical and privacy notes

- Uploaded images are analysed in memory and never stored; only the results and an image hash are kept.
- The service has no authentication. Deploy it only on trusted networks or behind an authenticating proxy
  (`docs/deployment.md`).
- Training sources keep their licences and attributions in the dataset manifests.
