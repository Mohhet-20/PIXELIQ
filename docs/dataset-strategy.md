# PIXELIQ — Dataset Strategy

Status: Phase 0 plan · Implemented in Phase 2

## 1. Goals

1. Supervised labels for six defect types with **ordinal severity** (none / mild / moderate / severe).
2. Full reproducibility: same config + same seed + same sources ⇒ byte-identical manifest and features.
3. **No leakage**: every variant of an original image lives in exactly one split.
4. An evaluation set that the model selection process has never seen, plus a real-world set for an honest
   estimate of generalization.

## 2. Data sources

### 2.1 Clean source images (for synthetic degradation)

| Candidate | Size | Quality | Licence | Role |
|---|---|---|---|---|
| **DIV2K** train + valid HR | 900 images, ~2K px | high, curated for restoration research | academic research use | **Preferred** primary source. Not redistributed; downloaded by script. |
| Wikimedia Commons "Quality images" | thousands | reviewed for technical quality | per-image CC licences | Fallback if DIV2K licence is unsuitable; attribution recorded per image. |
| Developer's own photos | tens | known | own work | Demo samples (`sample_data/`) and real-world test set. |

Final choice is confirmed in Phase 2 after licence review and recorded in `ml/reports/dataset_card.md`.

**Clean-source screening.** "Clean" sources can still contain mild noise, intentional bokeh or clipped
highlights. Mitigations:

- Downscale sources to the canonical resolution range before degrading (reduces sensor noise and residual blur).
- Automated screen on the original: reject sources with extreme global clipping (> 5 % pixels at 0 or 255),
  very low maximum regional sharpness, or very low dynamic range. Thresholds and rejected IDs are logged.
- Spot-check a random 5 % visually and record the outcome in the dataset card.

### 2.2 Real-world evaluation data (authentic distortions)

| Candidate | Content | Use |
|---|---|---|
| Self-captured set (target 60–100 photos) | phone photos deliberately blurred, under/over-exposed, high-ISO, re-compressed | Labelled by the developer **before** running the model; labels frozen in a committed CSV. Primary real-world test. |
| KonIQ-10k or LIVE-in-the-Wild (CLIVE) | authentic photos with MOS | Optional: Spearman/Pearson correlation of quality score vs. MOS. Licence permitting; never committed. |

Real-world sets are never used for training, threshold tuning or model selection.

## 3. Degradation catalogue

All degradations are applied to a source already resized to a **canonical resolution** (long side 1024, the
same as inference). Severity is defined on the effective parameter at that resolution, so labels mean the same
thing at training and serving time. A scale-augmentation subset is degraded at 1.5–2× and then downscaled,
with the label computed from the effective (downscaled) parameter.

| Defect label | Operations (one chosen per sample) | mild | moderate | severe |
|---|---|---|---|---|
| `blur` | Gaussian (σ px); motion (kernel length px, random angle); defocus (disk radius px) | σ 1.0–1.8 / L 5–9 / r 2–3 | σ 1.8–3.5 / L 9–17 / r 3–6 | σ 3.5–8 / L 17–35 / r 6–12 |
| `underexposure` | exposure shift in **linear light** (EV), optional gamma | −0.7 to −1.3 EV | −1.3 to −2.3 EV | −2.3 to −4 EV |
| `overexposure` | exposure shift in linear light with clipping | +0.7 to +1.3 EV | +1.3 to +2.0 EV | +2.0 to +3.5 EV |
| `noise` | Gaussian (σ on 0–255); Poisson-Gaussian (shot + read); salt-and-pepper; chroma noise | σ 4–8 | σ 8–16 | σ 16–40 (s&p density scaled equivalently) |
| `compression` | JPEG re-encode at quality q (OpenCV encoder) | q 30–45 | q 15–30 | q 3–15 |
| `corruption` | truncated JPEG stream (grey/garbage remainder), block displacement/shuffle, missing row bands, single-channel dropout, compound ≥ 3 severe degradations | small affected area (< 10 %) | 10–35 % | > 35 % or compound |

Bands are initial values. Phase 2 verifies on a visual grid that "mild" is actually visible and that adjacent
bands are distinguishable; adjusted bands are recorded in the config and the dataset card.

### Combinations

Real images often have co-occurring defects (dark + noisy is the most common). Generation mix per source:

- 1 clean copy (re-encoded losslessly, label all-none),
- ~6 single-defect variants covering each defect type with random severity,
- ~3 two-defect combinations from a plausibility list (underexposure+noise, blur+noise, compression+noise,
  overexposure+compression, blur+underexposure),
- ~1 corruption variant.

≈ 11 variants per source ⇒ ~9–10k samples from 900 sources. Class balance per (defect, severity) is reported;
the generator samples severities uniformly so each band has comparable support.

Labels for combinations are exact because each operation's parameters are known. Ordering of operations follows
a physical camera model where relevant (exposure → noise → compression).

## 4. Reproducibility

- Single config file `ml/configs/degradations.toml` (all ranges, mix, seed).
- One master seed; each sample's RNG is derived deterministically from `(master_seed, source_id, variant_index)`
  so regenerating one sample does not change any other.
- Manifest `ml/data/generated/manifest.csv`, one row per sample:
  `sample_id, source_id, source_sha256, split, variant_index, operations_json, labels (6 severity columns),
  output_path, output_sha256, generator_version, config_sha256`.
- Feature table `ml/data/features/features_v{schema}.csv` keyed by `sample_id`, produced by the **serving**
  feature extractor (`pixeliq.cv.features`) via the same decode → preprocess path.
- Dataset card `ml/reports/dataset_card.md` generated by script: sources, licence, counts per split/label,
  rejected sources, known limitations.

Generated images and features are git-ignored. The manifest summary and dataset card are committed.

## 5. Splitting — by source image, before generation

1. List screened source IDs; sort; shuffle with the master seed.
2. Assign **source IDs** to train / validation / test = 70 / 15 / 15.
3. Generate variants; each variant inherits its source's split.
4. Assertion in the pipeline and a unit test: the sets of `source_id` per split are pairwise disjoint.

Uses: train → fit; validation → model selection, hyper-parameters, calibration, decision thresholds;
synthetic test → evaluated **once** with the selected model; real-world set → evaluated once, reported separately.

If DIV2K is used, its official validation images (801–900) go entirely into the synthetic test split, so the
test sources are also disjoint from the dataset's training portion.

## 6. Limitations (to be repeated in the README)

- Synthetic degradations approximate, but do not reproduce, real optics and sensors (lens aberrations, rolling
  shutter, ISP denoising/sharpening, HDR tone mapping, mixed lighting).
- Severity bands are engineering definitions, not perceptual measurements.
- Source images skew toward well-composed photography; documents, medical, satellite, and industrial imagery
  are not represented.
- Intentional artistic choices (low-key photography, high-key, bokeh, film grain) may be flagged as defects.
- Synthetic test performance is an upper bound; the real-world set is the honest estimate and is small.
