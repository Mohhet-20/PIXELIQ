# PIXELIQ — Explanations and failure analysis

What PIXELIQ shows to explain a prediction, how each part is computed, and what it does **not** mean. The
model is a gradient-boosted tree ensemble on 60 measurements, so every explanation is about measurements and
the model's response to them, never about objects or pixels "causing" a defect.

## 1. Three layers

| Layer | Where | Computed from | Scope |
|---|---|---|---|
| **Evidence** | `defects[].evidence`, "Measured evidence" in each card | Each head's top features by validation permutation importance (at most 4, `ml/reports/model_selection.json`), with the image's value and training 5th/50th/95th percentiles with and without the defect | Global: which measurements the head relies on overall; the same features for every image |
| **Sensitivity** | `defects[].sensitivity`, "Sensitivity to the evidence" | The frozen model re-run with evidence features replaced (below) | This image: how its probability responds to those measurements |
| **Regional maps** | `regions`, "Regional measurements" | Per-tile Phase 2 measurements (`docs/regional-maps.md`) | Where in the image a measurement is high or low; not model-based |

## 2. Per-image sensitivity (controlled perturbation)

`backend/src/pixeliq/services/sensitivity.py`. For each defect:

1. Take the image's 60 measurements.
2. Replace one evidence feature by its **median in training images without that defect**
   (`train_without_defect.p50`, `ml/artifacts/reference/feature_reference.json`), keep the other 59, and run
   the frozen presence head and its calibrator. Repeat for each evidence feature, then replace all of them
   together.
3. Report the calibrated probability, its change from the actual probability (in percentage points) and
   whether it would still reach the frozen threshold.

All rows go through one batched `defect_probabilities` call on the frozen bundle (about 30 ms per image). The
predictions themselves are untouched: `backend/tests/test_sensitivity.py` checks that each perturbed
probability equals an independent model call, that a feature already at its reference value changes nothing,
that the returned predictions equal a direct call, and that older results without the field still load.

**How to read it.** "If `sharp_gradient_p99` had the typical value of sharp training images, this head's
probability would drop by 15 pp" describes *the model*. It is not a statement that the image is blurred
*because of* that value.

**Limits.**
- Measurements are correlated. Changing one alone can produce a combination no real image has, and the model's
  answer there has no ground truth.
- A small change does not make a measurement irrelevant: another, correlated feature may carry the same
  information (in the recorded blur example of `frontend/src/api/__fixtures__/analysis_disagreement.json`,
  `sharp_gradient_p99` and `sharp_tile_max` each lower the probability by the same 12 pp).
- The baseline (median without the defect) is one choice among many. Other baselines would give other
  numbers.
- Only the evidence features (at most 4 per head) are perturbed, not all 60.

## 3. Failure gallery (validation split)

`backend/scripts/failure_gallery.py` runs the frozen model on the 989 validation images. It lists, per presence
head, the false positives, the false negatives and the uncertain cases (within ±0.10 of the threshold), with
the strongest examples and each example's sensitivity. Output: `ml/reports/failure_gallery.md` and `.json`. The
test split is not loaded. The script stops if its macro F1 differs from the validation macro F1 recorded in the
release metadata (0.9416); it does not differ, so these are the frozen model's own predictions.
`backend/tests/test_failure_gallery.py` checks the committed files without the dataset.

**Thumbnails.** `backend/scripts/failure_examples.py` copies the gallery's examples whose source photograph is in
the public domain or CC0 (10 of 69 examples, two sources) as small thumbnails into
[`failure-examples.md`](failure-examples.md); the other sources (mostly CC BY-SA) are not redistributed. Five of
the ten are variants of one source, a painted portrait: its brushwork has few sharp edges, so the blur head
fires on every variant, including the undegraded one (91 % against a 49 % threshold).

Validation took part in model selection, so these rates are optimistic. The locked test evaluation
(`ml/reports/test_evaluation_2.md`, for the frozen model) is the better estimate; it discloses that the split
was evaluated once before for an earlier bundle.

| Head | FP | FN | Uncertain (wrong) | What the errors have in common |
|---|---|---|---|---|
| blur | 14 | 18 | 23 (10) | 7 of the 32 errors come from one source photo with little fine detail; its clean variant is called blurred at 91 %. Misses mostly co-occur with noise (13 of 18): impulse noise raises the sharpness measurements. |
| underexposure | 6 | 3 | 0 | Few errors. |
| overexposure | 4 | 10 | 10 (1) | All 4 false positives are on images with no other degradation. Misses are mild or moderate (none severe). |
| noise | 12 | 32 | 11 (4) | Compression is present in 31 of 32 misses and in all 12 false positives. JPEG smooths the noise the features measure, and its block artifacts can look like noise (the noise card already states an 11 % false-positive rate on compressed test images). |
| compression | 3 | 3 | 0 | Few errors. |
| corruption | 14 | 7 | 1 (1) | 11 false positives on images with no other degradation; misses are mostly mild (5 of 7). |

The noise and blur patterns agree with the limitations shown in their defect cards
(`backend/src/pixeliq/services/limitations.py`).
They are found on synthetic degradations of curated photographs; real-world failure modes have not been
measured (`docs/real-world-evaluation.md`).
