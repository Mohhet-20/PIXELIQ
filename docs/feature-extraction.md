# PIXELIQ — Feature Extraction Engine

Status: Phase 2 implementation · Feature schema `1.0.0` · 60 features · code in `ml/features/`

The feature engine turns an image into a fixed, ordered vector of **measurements**. It does not predict, it does
not label, and it applies no quality thresholds. Interpreting the measurements is the job of the trained models
(Phase 3) and the documented rules (Phase 4). The same code runs for training and for serving.

---

## 1. Architecture

```
bytes / file / array
   │  preprocessing.py   limits, magic bytes, strict decode (image_validator.decode_image),
   │                     EXIF orientation, alpha over white, grayscale → 3 channels
   ▼
PreparedImage            native RGB uint8 + analysis RGB (long side ≤ 1024) + input metadata
   │  context.py         AnalysisContext: luma, gradients, Laplacian, median residual, Immerkær
   │                     response, linear luminance, percentiles — each computed once, on demand
   ▼
families (schema order)  sharpness → exposure → contrast → noise → compression → corruption → color
   │  schema.py          names, order, units, version, fingerprint, validation
   ▼
ExtractionResult         ok + features (ordered, finite) + metadata + timings   — or —
                         ok = False + error code + message (no features, no metadata)
```

| Module | Responsibility |
|---|---|
| `ml/data_engineering/image_validator.py` | Strict decoding shared with the dataset pipeline (`decode_image`, `DecodedImage`, `ImageTooLargeError`) |
| `ml/features/preprocessing.py` | Resource limits, format allow-list, array validation, canonical analysis resolution |
| `ml/features/context.py` | Luma/linear conversions and cached intermediates |
| `ml/features/{sharpness,exposure,contrast,noise,compression,corruption,color}.py` | One family each: `FEATURES` (specs) + `compute(context)` |
| `ml/features/spec.py`, `schema.py` | `FeatureSpec`, ordered registry, version, fingerprint, `validate_features` |
| `ml/features/extractor.py` | Public entry points, error codes, timing, logging |
| `ml/features/table.py` | Feature table CSV I/O with schema checks |
| `ml/features/analysis.py` | Descriptive validation statistics (paired directions, rank AUC, texture dependence) |
| `ml/scripts/extract_features.py`, `feature_report.py` | Dataset extraction and validation report CLIs |

Dependencies: NumPy, OpenCV (headless) and Pillow only, the same pinned versions as Phase 1. Nothing new
was added.

## 2. Preprocessing

| Step | Rule |
|---|---|
| Input size | Empty input → `empty_input`; more than 50 MiB → `file_too_large`. For files, the size is checked before reading. |
| Format | Identified from magic bytes, never from the extension. JPEG, PNG, WEBP, BMP and TIFF are supported; anything else → `unknown_format`. A format outside the configured allow-list → `format_not_allowed`. |
| Decode | Strict. Truncated or malformed data → `decode_failed`. More than 50 MP (the Pillow bomb guard) → `image_too_large`. Only the first frame of a multi-frame file is used, and `n_frames` is recorded. 16-bit data is scaled to 8 bits. |
| Orientation | EXIF orientation is applied. `stored_width/height` (as stored in the file) and `width/height` (as displayed) are both kept in the metadata. |
| Alpha | Composited over opaque white, the same rule the dataset decoder uses. Arrays take the identical Pillow path, so bytes and arrays give identical pixels. `has_alpha` and `alpha_transparent_fraction` are recorded, so a consumer can tell when white fill dominates the measurements. |
| Grayscale | Replicated to three channels. `grayscale_content` is true whenever all three channels are equal. |
| Dimensions | Short side under 64 px → `image_too_small`. Aspect ratio over 20:1 → `unsupported_dimensions`. These limits make every statistic well defined (at least two 8-px blocks and four 16-px cells per axis); they are not quality judgements. |
| Arrays | Must be `uint8` with shape (H, W), (H, W, 1), (H, W, 3) RGB or (H, W, 4) RGBA; anything else → `invalid_array`. |
| Analysis resolution | Area-downscaled (`INTER_AREA`) so that the long side is at most 1024 px. Images are never upscaled, and `analysis_scale` is recorded. This matches the dataset's canonical size, so dataset samples are measured at scale 1.0. |
| Native grid | Blocking is measured on a central crop of the native image (at most 2048 px per side, origin on the 8-px grid), because resampling destroys the 8-px block structure. |

**Luminance conventions.** Y' = (299 R' + 587 G' + 114 B') / 1000 (BT.601 weights) is computed on
gamma-encoded values and kept as an unrounded float. The integer form maps grey pixels exactly to their level.
Exposure "key" uses linear light instead: sRGB values are decoded (IEC 61966-2-1, via a 256-entry table) and
weighted by Rec. 709, Y = 0.2126 R + 0.7152 G + 0.0722 B.

**Resource bounds.** Inputs above the limits are refused before or during decoding. Within the limits, memory
grows with image size: the native RGB array (up to 150 MB at 50 MP), Pillow's decode buffers, and float64
intermediates at analysis resolution (about 8 MB each at 1024 px) and on the native crop (up to 32 MB).
Measured peaks of NumPy/Python allocations (Pillow and OpenCV buffers come on top):

| Image | Measured peak | Extraction time |
|---|---|---|
| 1024-px dataset sample | about 106 MB | — |
| 33 MP image | about 372 MB | about 1.1 s |

A 50 MP upload can therefore need well over 0.5 GB. Serving must bound concurrency accordingly (§10).

**Processing contract.** Every rule above that can change pixel values or feature values is recorded in the
`processing` block of the schema document (`schema.processing_contract`). This covers:
- the decoder: Pillow, strict mode, magic-byte format detection, the supported formats, first frame only, ICC
  profiles ignored;
- EXIF transposition, RGB and grayscale conversion, the alpha mode list and white background, and the
  16-bit, 32-bit integer and float scaling rules;
- the analysis long side, `INTER_AREA` interpolation, no upscaling and the size rounding;
- the native-grid crop;
- the border mode (`BORDER_REFLECT`, plus the two OpenCV operations without a border option);
- the luma formula and its 8-bit rounding, the linear-luminance weights, the percentile method (`linear`),
  the median filter, the Sobel scale, and the floating-point error policy.

The block is generated from the same constants the code uses (`image_validator.ALPHA_BACKGROUND`,
`SIXTEEN_BIT_PEAK`, `context.BORDER_MODE`, `RESIZE_INTERPOLATION`, `PERCENTILE_METHOD`, `NATIVE_CROP`, `BT601`,
`REC709`, `SOBEL_SCALE`). Changing any of them therefore changes the fingerprint (§5), and tests check this.

**Determinism.** No randomness is used and no state is shared between calls. Identical input gives identical
features and metadata; only `timings_ms` varies. The dataset CLI writes byte-identical tables with 1 or more
workers (tested). Pillow's process-global decoding flags are protected by a lock. The engine does not change
OpenCV's global thread count. The dataset CLI sets it to 1 in each worker process, which is also faster (§9).

## 3. Missing and inapplicable values

No feature is ever NaN, ±inf, missing or imputed.

- Every image that passes preprocessing gets every feature. The validation limits exist so that every
  statistic is defined, and inputs that cannot support the computation are rejected with an error code.
- A failed extraction returns **no** feature vector and no metadata. `ExtractionResult.vector()` raises.
- Ratios carry small, documented stabilising constants (for example "+ 1 luma²"). On a constant image they
  give the physically correct value, such as 0 detail or a neutral blockiness of 1, rather than 0/0. These
  constants are not fill values: each one is part of the feature's definition.
- "Inapplicable" features take their true value. Chroma noise, saturation and colourfulness of grayscale
  content are exactly 0. `grayscale_content` and the alpha fields in the metadata let a model distinguish
  "no colour" from "muted colour".
- Floating-point errors (divide, invalid, overflow) raise inside feature code instead of producing NaN.
  Every vector is then validated for names, order and finiteness. Either failure gives
  `feature_computation_failed` / `non_finite_feature`. Neither occurred on any test image or dataset sample.
- `-0.0` is normalised to `0.0`.

## 4. Feature definitions

Notation: Y' is luma (0–255) at analysis resolution, and "tiles" means a 4×4 grid of near-equal tiles. Units:
`luma` means Y' levels, `fraction` is in [0, 1], and `ratio` is dimensionless and ≥ 0.

### 4.1 Sharpness (12) — `sharpness.py`

Blur removes high spatial frequencies, so each feature measures high-frequency content differently. All of
them also scale with scene contrast and texture: a sharp photograph of a plain wall scores low. The
normalised, spectral and tile features help separate softness from content.

| Feature | Unit | Definition |
|---|---|---|
| `sharp_laplacian_var` | luma² | Var(∇²Y'), 4-neighbour Laplacian [[0,1,0],[1,−4,1],[0,1,0]] (Pech-Pacheco et al., 2000) |
| `sharp_laplacian_var_norm` | ratio | `sharp_laplacian_var` / (Var(Y') + 1) — divides out global contrast |
| `sharp_tenengrad_mean` | (luma/px)² | mean(Gx² + Gy²), 3×3 Sobel scaled by 1/8 to luma per pixel |
| `sharp_gradient_p50/p90/p99` | luma/px | percentiles of the Sobel magnitude √(Gx² + Gy²) |
| `sharp_edge_density` | fraction | Canny edge pixels (thresholds 50/150, L2 gradient) / all pixels |
| `sharp_hf_energy_ratio` | fraction | Y' − mean(Y'), Hann window, zero-padded to OpenCV's next efficient FFT size, power spectrum P(f); Σ P(f ≥ 0.25 cyc/px) / Σ P(f > 0). 0 for a constant image |
| `sharp_multiscale_ratio` | ratio | `sharp_laplacian_var` / (Laplacian variance of Y' area-downscaled ×½ + 1). Blur removes the finest scale first, so the ratio falls |
| `sharp_tile_max/median/min` | luma² | Laplacian variance per tile: maximum, median, minimum. A high max with a low min means part of the image is sharp |

### 4.2 Exposure, histogram, regional (21) — `exposure.py`

| Feature | Unit | Definition |
|---|---|---|
| `lum_mean`, `lum_median` | luma | mean and median of Y' |
| `lum_p01/p05/p25/p75/p95/p99` | luma | percentiles of Y' (linear interpolation) |
| `lum_dark_fraction` | fraction | share of pixels with Y' < 32 (lowest eighth of the range) |
| `lum_bright_fraction` | fraction | share of pixels with Y' > 223 (highest eighth) |
| `exposure_shadow_clip_fraction` | fraction | share of pixels whose R, G **and** B are all ≤ 2 (no detail in any channel) |
| `exposure_highlight_clip_fraction` | fraction | share of pixels with **any** channel ≥ 253 (detail lost in at least one channel) |
| `exposure_key_ev` | EV | log₂( exp(mean(ln(10⁻⁴ + Y_lin))) / 0.18 ): log-average linear luminance (Reinhard et al., 2002) relative to mid-grey. Exposure is multiplicative in linear light, so −1 stop moves it by −1 EV until clipping. Bounded below by log₂(10⁻⁴/0.18) ≈ −10.8 |
| `hist_entropy` | bits | Shannon entropy of the 256-bin histogram of rounded Y' |
| `hist_skewness` | — | m₃ / (m₂ + 1)^1.5 (central moments of Y'); the +1 luma² floor makes a constant image 0 |
| `hist_occupied_fraction` | fraction | share of the 256 levels that occur |
| `region_lum_tile_min/max/std` | luma | minimum, maximum and standard deviation of the tile mean Y' |
| `region_highlight_clip_tile_max` | fraction | highest highlight-clip fraction of any tile (localized clipping) |
| `region_shadow_clip_tile_max` | fraction | highest shadow-clip fraction of any tile (localized crushed shadows) |

The 32/223 and 2/253 levels define *what is counted*. They are fixed parts of the measurements and are not
decision thresholds. Whether 3 % clipped highlights is a defect is decided by the model.

### 4.3 Contrast (5) — `contrast.py`

| Feature | Unit | Definition |
|---|---|---|
| `contrast_rms` | luma | standard deviation of Y' |
| `contrast_range_p05_p95` | luma | p95 − p5 of Y' |
| `contrast_range_p01_p99` | luma | p99 − p1 of Y' |
| `contrast_michelson_p05_p95` | ratio | (p95 − p5) / (p95 + p5 + 1): robust Michelson contrast (range relative to level) |
| `contrast_local_mean` | luma | mean over pixels of the 7×7 neighbourhood standard deviation; falls under blur and haze even when the global range does not |

### 4.4 Noise (6) — `noise.py`

Texture must not automatically count as noise. Immerkær's operator
[[1,−2,1],[−2,4,−2],[1,−2,1]] cancels constant and linear structure and pure horizontal or vertical stripes,
but fine isotropic texture still raises it. The estimators therefore differ in where they look:

| Feature | Unit | Definition |
|---|---|---|
| `noise_sigma_global` | luma | √(π/2)/6 · mean\|Immerkær(Y')\| over the whole image (Immerkær, 1996). Texture-sensitive reference |
| `noise_sigma_flat_p10` | luma | the same estimate per 16×16 cell; 10th percentile across cells, so it reads the flattest areas |
| `noise_sigma_cells_p50` | luma | median of the per-cell estimates |
| `noise_mad_residual` | luma | 1.4826 · MAD of (Y' − median₃ₓ₃(Y')) over pixels at or below the 25th percentile of gradient magnitude. Proportional to σ, not calibrated to it |
| `noise_impulse_fraction` | fraction | share of pixels brighter than the maximum, or darker than the minimum, of all 8 neighbours by more than 48 levels (isolated impulses: salt-and-pepper, hot/dead pixels). Lines and edges always have similar neighbours along them, so fine detail rarely qualifies. Revised during validation (§8) |
| `noise_chroma_sigma_flat` | luma | mean of the flat-cell (p10) estimate on R' − Y' and B' − Y'; 0 for grayscale content |

On a uniform grey image with σ = 10 per-channel Gaussian noise, the luma noise is 10 · √(0.299² + 0.587² +
0.114²) ≈ 6.7. The tests check that both the global and the flat-cell estimators recover this value within
15–25 %.

### 4.5 Compression / 8-px grid boundaries (3) — `compression.py`

With D(c) = mean over rows of \|Y'(r, c+1) − Y'(r, c)\| and M(p) the mean of D over columns with c mod 8 = p:

  B_h = (max_p M(p) + 0.1) / (mean of M over the other seven phases + 0.1)

B_v is the same for rows, and `compression_blockiness_mean` = (B_h + B_v)/2. With no 8-px periodicity all
phases are alike and B ≈ 1 (exactly 1 for a constant image). JPEG block boundaries raise one phase.
Taking the maximum over phases makes the measure independent of where the grid starts (cropping or rotation).
Only pixels are used. Container metadata such as quantization tables is excluded because it would leak labels
on this dataset (`dataset-engineering.md` §5.3). The 0.1-luma stabiliser is part of each feature's recorded
definition.

**This is a general grid-boundary indicator, not a JPEG detector.** It responds to anything that puts steps
on an 8-px grid:
- JPEG and other block-transform codecs;
- block-shuffle corruption: the shuffled 32-px blocks lie on the 8-px grid;
- re-encoded content, such as the truncation samples, which are JPEG-encoded at quality 92 before being cut;
- any periodic, grid-aligned image structure (tiles, screens, pixel art, upscaled block content).

Rank AUC of `compression_blockiness_mean` against clean images on the train split:

| Operation | AUC |
|---|---|
| JPEG compression | 1.000 |
| Block shuffle | 0.979 |
| JPEG truncation | 0.805 |

The truncation samples carry compression label 0, so on this dataset the feature also partly encodes a
generator artefact. Phase 3 must therefore report each model's performance **per degradation operation**,
not only per defect, so that a compression head firing on corruption samples, or a corruption head relying on
blockiness, becomes visible.

**Ringing is not measured.** Without a reference image, codec ringing is hard to separate from sharp natural
edges, fine texture and noise. No ringing score was validated for this project, so none is included.

### 4.6 Corruption (9) — `corruption.py`

Undecodable files never get here (§2). This family measures structure typical of **decodable images with
damaged content**: constant fills where data was lost, garbage rows, displaced blocks, a missing channel.

**These are model inputs, not corruption detectors.** Each one also responds to ordinary content. The
evidence below comes from the 422 clean train images, from inspecting the highest-scoring ones, and from
pinned tests in `test_features_directional.py`:

| Feature(s) | Ordinary content that triggers it | Evidence |
|---|---|---|
| Uniform rows (all, mid-tone, longest run) | Smooth backgrounds whose brightness changes only vertically (cloudless sky, studio backdrop); all-white rows in overexposed images (excluded by the mid-tone variant) | Clean images: 1.4 % non-zero, maximum 0.32 (sky, grey backdrop). A sky gradient scores 1.0 in the tests |
| Constant 8×8 blocks (all, mid-tone) | Sky, water, studio backgrounds, any smooth region; blur and strong JPEG compression create more, noise removes them | Clean images: 93 % non-zero, p95 0.50, maximum 0.90. AUC against clean: blur 0.73, JPEG 0.78, Gaussian noise 0.04. This feature is mostly a smoothness measure |
| Row and column jump ratios | Horizons, architectural ledges and facades, abrupt scene boundaries; they fall with blur | Clean images: p95 8.2 (rows) and 7.3 (columns), maximum 34 (facade) and 17. A horizon (> 10) and a facade (> 10) are in the same range as a lost band in the tests |
| Row-activity jump ratio | Abrupt change of detail between rows, e.g. textured ground under smooth sky | Clean images: p95 0.85, maximum 1.76 |
| Dead-channel fraction | Naturally low channel values in non-dark areas, e.g. deep blue sky (red near 0) and saturated flowers; clipping under Gaussian noise | Clean images: 79 % non-zero, p99 0.149, maximum 0.245 (blue sky). A blue sky scores 1.0 in the tests; AUC 0.76 for Gaussian noise |

The features that do separate specific damage on this dataset:

| Feature | Damage | AUC against clean |
|---|---|---|
| Uniform-row features | Truncation | 0.995 |
| Row-activity jump | Band loss | 0.984 |
| Dead-channel fraction | Channel dropout | 0.985 |

Only the combination of features, in context with exposure, sharpness and colour, can separate damage from
content, and that is the Phase 3 model's task.

| Feature | Unit | Definition |
|---|---|---|
| `corrupt_uniform_row_fraction` | fraction | rows whose Y' standard deviation < 1 |
| `corrupt_uniform_midtone_row_fraction` | fraction | uniform rows with mean Y' in [16, 239] (excludes clipped sky and black borders) |
| `corrupt_longest_uniform_run` | fraction | longest run of consecutive uniform rows / height |
| `corrupt_constant_block_fraction` | fraction | 8×8 blocks with Y' standard deviation < 1 |
| `corrupt_constant_midtone_block_fraction` | fraction | constant 8×8 blocks with mean Y' in [16, 239] |
| `corrupt_row_jump_ratio` | ratio | max_r d(r) / (median_r d(r) + 1), d(r) = mean\|Y'(r+1,·) − Y'(r,·)\| |
| `corrupt_col_jump_ratio` | ratio | the same between neighbouring columns |
| `corrupt_row_activity_jump_ratio` | ratio | max_r \|a(r+1) − a(r)\| / (median a + 1), a(r) = mean\|Y'(r, c+1) − Y'(r, c)\|: an abrupt change of within-row detail |
| `corrupt_dead_channel_fraction` | fraction | max over R, G, B of the share of pixels with Y' ≥ 32 whose channel is ≤ 2 (a channel missing where the scene is not dark) |

### 4.7 Colour (4) — `color.py`

| Feature | Unit | Definition |
|---|---|---|
| `color_saturation_mean/std` | fraction | HSV saturation (max − min)/max, 0 where max = 0 |
| `color_colorfulness` | luma | Hasler & Süsstrunk (2003): √(σ_rg² + σ_yb²) + 0.3 √(μ_rg² + μ_yb²), rg = R − G, yb = (R + G)/2 − B |
| `color_cast` | ratio | distance of the mean chromaticity (μ_c + 1)/Σ(μ + 1) from neutral (⅓, ⅓, ⅓) — gray-world colour cast |

## 5. Schema and versioning

- **Order** is fixed: the family order in `schema.FAMILY_MODULES`, then the order within each family. The
  same order is used for the result mapping, `ExtractionResult.vector()`, the CSV header and
  `feature_schema.json`.
- **Version** `FEATURE_SCHEMA_VERSION` uses semantic versioning:
  - MAJOR: a feature is renamed, removed or reordered, or its computation or the analysis resolution changes.
  - MINOR: features are appended.
  - PATCH: no value changes.
- **Fingerprint**: SHA-256 of the schema document. The document contains the version, the analysis
  resolution, the **processing contract** (§2), and every feature's name, family, unit and description,
  where the descriptions state the parameters.
  - `ml/tests/test_features_schema.py` pins the fingerprint and checks that changing any contract constant
    changes it.
  - Schema 1.0.0 at 1024 px: `4954989d7cd119f98bcc97225db1578d7b57703289958afe0629d945cbcf1119`.
- **Runtime library versions** (Python, NumPy, OpenCV, Pillow) are written to `feature_schema.json` under
  `runtime`, **outside** the fingerprinted document.
  - The fingerprint identifies the feature *definition*. That definition must stay identical across
    machines and patch upgrades, or every reinstall would invalidate a trained model.
  - Numerical drift caused by a library change is a different risk, and the golden-vector tests catch it.
  - `read_feature_table` logs a warning when a table was written with different library versions.
- **Golden vectors** (`ml/tests/test_features_golden.py`, `ml/tests/golden_features.json`): all 60 values
  are pinned for three synthetic PNG images, whose pixel SHA-256 is also pinned:
  - an RGB scene;
  - a 1280×960 block-quantised, damaged image that also exercises the analysis downscale and the native crop;
  - a grey image with alpha.

  The fixtures use integer arithmetic only (no random generator, no trigonometry, no OpenCV). The tolerance
  is |Δ| ≤ 1e-9 + 1e-6·|value|: float64 summation-order noise is about 1e-12, while any definitional change
  moves values far more. Checked: changing the blockiness stabiliser, the alpha background, the analysis
  interpolation, the border mode or the native crop breaks 3–37 pinned values each.

  To re-pin after a reviewed schema change, run with `PIXELIQ_UPDATE_GOLDEN=1`.
- **Metadata** (format, mode, sizes, orientation, alpha, frames, analysis scale, schema version and
  fingerprint) is returned separately from the features and is never part of the vector.
- **Error codes**: the `ERROR_CODES` constant (§2, §3). The dataset CLI adds `manifest_hash_mismatch` when a
  file differs from `samples.jsonl`.

## 6. Running extraction and tests

```powershell
.venv\Scripts\python -m pytest                                # all tests (Phase 1 + 2), synthetic fixtures only
.venv\Scripts\python -m ml.scripts.extract_features           # every sample -> ml/datasets/features/ (git-ignored)
.venv\Scripts\python -m ml.scripts.feature_report --split train
```

`extract_features` options: `--split` (repeatable), `--limit N`, `--workers N`, `--out-dir`. Outputs, all
git-ignored:
- `features.csv`: `sample_id` plus the 60 features. Values are written with `repr`, so they round-trip exactly.
- `feature_schema.json`
- `extraction_log.jsonl`: per sample, the status, error, metadata and timings.
- `extraction_summary.json`

`feature_report` accepts only `train` or `validation`, so the test split cannot influence feature decisions.
It writes `ml/datasets/features/report/feature_report_<split>.{json,md}` in two separate parts:

- **`operational_health`** covers all splits: extraction counts, error codes, per-stage timings, and the
  non-finite check over the whole table. It tells whether extraction worked and is never used to choose or
  interpret features.
- **`analysis`** covers the requested split only: distributions, paired directions, separability and texture
  dependence. `build_report` refuses any other split.

In code:

```python
from pathlib import Path
from ml.features import extract_features_from_file, FEATURE_NAMES

result = extract_features_from_file(Path("photo.jpg"))
if result.ok:
    x = result.vector()            # float64[60] in FEATURE_NAMES order
else:
    print(result.error.code)       # e.g. "decode_failed"; there is no vector
```

## 7. How ML should consume the vectors

1. Read the table with `ml.features.table.read_feature_table`. It refuses a table whose header or schema
   fingerprint does not match the code. Join it to `samples.jsonl` on `sample_id` to get labels and splits,
   because the table holds measurements only.
2. Store the schema fingerprint in the model bundle, and refuse to serve vectors with another fingerprint.
3. Fit every preprocessing step (scaling, transforms) on the **train** split only. Many features are heavy-tailed
   (Laplacian variance, Tenengrad, jump ratios). Tree models need no transform; linear models should use
   `log1p` on these. That choice is made in Phase 3, on train/validation data.
4. Several features are strongly correlated by construction: luma percentiles, the three blockiness values,
   the uniform-row variants. Feature selection follows `ml-strategy.md` §3 (train split only).
5. Failed extractions are excluded from training and become an explicit `integrity` result at serving time,
   never a prediction.

## 8. Validation findings

Generated by `feature_report --split train` from the full extraction. The numbers below are copied from
`ml/datasets/features/report/feature_report_train.md` (git-ignored; regenerate with the commands in §6).

Run of 2026-12-05 with schema 1.0.0 over the full Phase 1 build (6,615 samples). The values were first
produced under fingerprint `92e4cc6e…`. After the processing contract was added to the schema (fingerprint
`4954989d…`), all 6,615 samples were re-extracted, and the table was byte-identical. All
analysis uses the **train** split (4,628 samples, 422 sources). The test split was not looked at.

**Extraction health.** 6,615 of 6,615 samples were measured, with 0 failures and 0 non-finite values. Every
file matched its manifest SHA-256.

**Paired directions.** Each comparison pairs a single degradation at severity ≥ 1 with the clean variant of
the same source. The expected direction was stated before the run (`analysis.EXPECTED_DIRECTIONS`).
Agreement is the share of pairs that moved as expected:

| Operation (pairs) | Feature → agreement |
|---|---|
| Gaussian / motion / defocus blur (146 / 157 / 119) | all six sharpness and local-contrast features decrease in 100 % of pairs |
| Underexposure (422) | `lum_mean`, `lum_median`, `exposure_key_ev` decrease in 100 %; `lum_dark_fraction` increases in 99.5 % (2 ties) |
| Overexposure (422) | `lum_mean`, `lum_median`, `exposure_key_ev` increase in 100 %; highlight clipping in 99.8 % (1 tie) |
| Gaussian noise (289) | all five σ estimators increase in 100 % |
| Salt-and-pepper (133) | `noise_impulse_fraction`, `noise_sigma_global` increase in 100 % |
| JPEG compression (422) | `compression_blockiness_mean` increases in 100 % (h 99.8 %, v 99.5 %) |
| JPEG truncation (106) | mid-tone uniform rows, mid-tone constant blocks and the longest uniform run increase in 100 % |
| Band loss (94) | row-activity jump 100 %, row jump 97.9 % |
| Block shuffle (96) | column jump 90.6 %, row jump 81.3 % |
| Channel dropout (118) | dead-channel fraction 99.2 %, colour cast 83.1 % |

The weakest agreements involve displaced blocks and channel loss in small regions. There, the content of the
moved block can resemble its neighbours, and the colour shift can cancel the scene's own cast. Those
corruption types need several features combined.

**Univariate separability.** Rank AUC between clean samples and single-defect samples. The value is
descriptive only: no threshold is derived from it, and 0 and 1 are equally good, differing only in direction.

| Defect (n) | Best features (AUC) | Best-feature median: clean / severity 1 / 2 / 3 |
|---|---|---|
| blur (422) | `sharp_tile_max` 0.005, `sharp_multiscale_ratio` 0.006, `sharp_laplacian_var` 0.007 | 5033 / 119 / 21.8 / 2.4 |
| underexposure (422) | `hist_occupied_fraction` 0.004, `lum_p99` 0.006 | 0.988 / 0.719 / 0.565 / 0.367 |
| overexposure (422) | `exposure_highlight_clip_fraction` 0.992, `lum_p99` 0.991 | 0.0008 / 0.264 / 0.442 / 0.685 |
| noise (422, Gaussian + impulse) | `noise_chroma_sigma_flat` 0.947, `noise_sigma_flat_p10` 0.943 | 0.098 / 4.54 / 8.81 / 18.3 |
| compression (422) | `compression_blockiness_mean` 1.000, `_h` 1.000, `_v` 0.996 | 1.075 / 1.451 / 1.696 / 2.813 |
| corruption (414) | `corrupt_row_jump_ratio` 0.784, `corrupt_row_activity_jump_ratio` 0.764 | 2.32 / 3.93 / 5.00 / 8.37 |

For salt-and-pepper samples alone, `noise_impulse_fraction` reaches AUC 0.987 / 0.998 / 1.000 at severity
1 / 2 / 3. For every defect, the best feature's median changes monotonically with severity, in the direction
the measurement is associated with the degradation: up for overexposure, noise, compression and corruption,
down for blur and underexposure. No single feature separates corruption well (best AUC 0.78), because each
corruption type is caught by a different feature. Corruption is a multivariate problem for Phase 3.

**Texture versus noise.** Spearman correlation with `sharp_laplacian_var` (a texture proxy) over the 422 clean
train images: `noise_sigma_global` 0.93 and `noise_sigma_cells_p50` 0.82, i.e. strongly texture-driven.
`noise_sigma_flat_p10` 0.27, `noise_mad_residual` 0.25 and `noise_chroma_sigma_flat` 0.26 are much less so.
The synthetic test `test_texture_is_not_counted_as_noise` shows the same ordering.

**Revision made during validation.** The first version of `noise_impulse_fraction` (\|Y' − median₃ₓ₃\| > 64)
correlated with texture at 0.94. It was the single best "blur" separator only because blur erased the fine
detail it miscounted as impulses. Its train-split median was 0.0016. It was redefined as isolated pixels
relative to all eight neighbours, with the level set at 48 from the 8-bit range and not searched. On
the train split the median is now 0.00005; on clean train images it is 0.00013 (p99 0.0034). Rank
correlation with texture remains 0.89, but the magnitudes are more than ten times smaller, and the feature no longer appears among the blur separators. No other
feature was changed in response to the data, and the test split was not used.

**Degenerate features.** No feature is constant on the train split. The uniform-row features are 0 on about
90 % of samples: they respond mainly to fill-type damage and to some smooth backgrounds (§4.6).

**Confounds found during the audit.**
- `compression_blockiness_mean` also separates block shuffle (AUC 0.979) and JPEG truncation (0.805) from
  clean images, because both put structure on the 8-px grid (§4.5).
- Several corruption features are non-zero on many clean images (§4.6).

These are recorded properties of the measurements, not defects to be removed. Phase 3 must report each
model's performance per degradation operation.

## 9. Performance

**All numbers in this section are environment-dependent.** They come from one development laptop (Windows 11,
Python 3.11.9, 1024-px PNG dataset samples, decode included). They change with:
- the CPU and its power state (mains or battery, power plan, thermal state);
- the number of parallel workers and the OpenCV thread setting;
- the image size and sample;
- background load.

They are evidence of order of magnitude, not a guarantee. Two kinds of measurement are reported and must not
be mixed:

- **Latency**: the time for one image in one process, which is what a single upload waits for.
- **Throughput**: images per second across parallel workers. In these runs, per-image time inside each worker
  rises because the workers compete for cores and memory bandwidth.

| Measurement | Conditions | Result |
|---|---|---|
| Latency, p50 | 1 process, OpenCV 1 thread, 40 train samples, mains power | 268 ms |
| Latency, p50 | same samples, OpenCV default threading, mains power | 344 ms |
| Latency, p50 | same samples, either thread setting, **on battery** (CPU at about 2.3 GHz) | about 575–600 ms |
| Per-image time inside a worker, p50 / p95 | 8 worker processes, OpenCV 1 thread each, full dataset | 416 / 546 ms |
| Throughput | 4 workers, 6,615 images | 525 s, about 12.6 images/s |
| Throughput | 8 workers, 6,615 images | 355 s, about 18.6 images/s |

The roadmap target of < 300 ms at 1024 px was reached in one configuration only: single process, OpenCV
limited to one thread, laptop on mains power. **It is not met in general**: on battery the same code took about
twice as long. Whether the target holds must be measured on the target serving hardware.

Results are numerically identical with one OpenCV thread and with the default thread pool, and with 4 and 8
workers: the extracted feature tables are byte-identical. The thread setting therefore affects speed only.

The most expensive families are sharpness (FFT, gradients) and noise (three Immerkær passes, median filter).
The Phase 2 performance changes left every value bit-for-bit unchanged:
- exact histogram percentiles;
- table-based sRGB decoding;
- OpenCV channel maxima;
- an FFT zero-padded to an efficient size;
- reuse of the analysis-resolution luma and of the neighbour-difference arrays across families;
- a single RGBA conversion for alpha images.

The re-extracted table was verified to be byte-identical after these changes.

A repeatable benchmark (a fixed sample list, warm-up, latency and throughput reported separately, and the
conditions recorded) does not exist yet. It should be added to the repository in Phase 4, together with the
serving configuration, and run on the target hardware.

## 10. Limitations

1. **Synthetic validation.** The direction checks and AUCs come from synthetic degradations of clean, curated
   photographs. They show that the features respond to those operations. They are not evidence of accuracy on
   real camera defects; that is evaluated in Phase 7.
2. **Content confounding.** Sharpness, contrast and the global and median noise estimators all depend on scene
   content and texture. A smooth scene looks "soft" and a finely textured one looks "noisy" to those
   estimators. No single feature is a defect detector; the model must combine them.
3. **Flat-area noise estimators need flat areas.** On images that are textured everywhere,
   `noise_sigma_flat_p10` and `noise_mad_residual` become upper bounds on the noise, not estimates of it.
   Signal-dependent (Poisson) and spatially correlated noise, typical of real sensors after demosaicing and
   denoising, were not part of the validation data.
4. **Blocking requires the original grid and is not JPEG-specific.** Blockiness is invisible once an image was
   resized or cropped by a non-multiple of the block size *after* compression. It also responds to block
   shuffle, re-encoded truncated files and periodic grid-aligned content (§4.5). Ringing and other codec
   artefacts are not measured. Containers' quantization tables are deliberately ignored.
5. **Corruption features cover common structural damage only:** constant fills in scan order, garbage rows,
   displaced blocks and a missing channel. Column-wise fills, damage that resembles natural content, and
   semantic defects are not recognised. Truncated files are rejected by the strict decoder, not measured. A
   tolerant "partial decode" mode for uploads was not implemented. Each corruption feature also responds to
   ordinary content: sky, water, studio backgrounds, horizons, facades, blue skies (§4.6). They are model
   inputs, not standalone detectors.
6. **Fixed counting levels.** The dark/bright (32/223), clipping (2/253), uniformity (σ < 1) and impulse (48)
   levels are fixed parts of the measurement definitions. They were chosen from the 8-bit range, not tuned on
   data. Other choices would give other, equally valid, measurements.
7. **Alpha** is composited over white. A mostly transparent logo is measured as a mostly white image, and
   `alpha_transparent_fraction` flags this case.
8. **Resolution.** Images smaller than 1024 px are measured at native size, so scale-dependent features of
   small images are not directly comparable to the 1024-px training data. `analysis_scale` records this.
9. **Colour management.** Embedded ICC profiles are ignored: all inputs are treated as sRGB.
10. **No semantic understanding.** The engine measures pixels. It does not recognise objects, faces,
    composition or aesthetic quality.
11. **Serving constraints for Phase 4.** The library is correct but not yet a serving configuration:
    - **Decoding is serialised.** A process-wide lock around Pillow decoding (it protects the global
      decompression-bomb limit) means threads in one process decode one image at a time. Parallel serving
      needs worker processes, or a decoder setup without the global limit.
    - **Memory grows with image size.** Measured peaks are about 106 MB per 1024-px image and about 372 MB for a
      33 MP image (§2), excluding Pillow and OpenCV buffers. A 50 MP upload can exceed 0.5 GB.
    - **Bounded concurrency is required.** The service must cap concurrent extractions and set per-request
      limits: upload size, time and memory. Without them, a burst of large uploads can exhaust memory.
    - **OpenCV threads belong to application startup.** The library never calls `cv2.setNumThreads`, because
      that is a process-global setting. The dataset CLI sets one thread per worker process. A service must
      choose the setting once at startup, together with its worker count, and measure it on the target
      hardware (§9).

## 11. References

- Immerkær, J. (1996). Fast noise variance estimation. *Computer Vision and Image Understanding* 64(2).
- Pech-Pacheco, J. L. et al. (2000). Diatom autofocusing in brightfield microscopy: a comparative study. *ICPR*.
- Reinhard, E. et al. (2002). Photographic tone reproduction for digital images. *SIGGRAPH*.
- Hasler, D., Süsstrunk, S. (2003). Measuring colourfulness in natural images. *SPIE Human Vision and
  Electronic Imaging*.
- IEC 61966-2-1 (sRGB); ITU-R BT.601; ITU-R BT.709.
