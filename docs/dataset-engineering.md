# PIXELIQ — Dataset Engineering

Status: Phase 1 implementation · Authoritative description of how the PIXELIQ training/evaluation dataset is
built. It supersedes the planning notes formerly in `dataset-strategy.md`.

All counts quoted for the current build come from the generated dataset card
[`ml/reports/dataset_card.md`](../ml/reports/dataset_card.md) and its machine-readable twin
`ml/reports/dataset_summary.json`. Nothing in this document is a hand-entered statistic.

### Terminology: three data stages

| Stage | What it is | Where | Committed? |
|---|---|---|---|
| **Original source image** | The third-party file exactly as downloaded (Wikimedia-rendered 1920 px thumbnail), under its own licence | `ml/datasets/source/<dataset>/images/` | No (only its provenance, in `ml/source_lists/`) |
| **Prepared source** | A canonicalised copy of an accepted original: EXIF-oriented, RGB, downscaled to 1024 px long side, stored losslessly. Same scene, no added defect | `ml/datasets/prepared/sources/` | No |
| **Generated sample** | A synthetic derivative of one prepared source, produced by recorded operations. The `clean` variant is a lossless copy of the prepared source, and every other variant is degraded | `ml/datasets/generated/<split>/` | No |

Labels exist only for generated samples. Originals and prepared sources carry provenance and screening
statistics, not quality labels. Every reported dataset statistic distinguishes the two levels:
"sources" counts prepared sources, "samples" counts generated samples.

---

## 1. Dataset sources

| Source | Status | Role |
|---|---|---|
| **Wikimedia Commons — [Category:Quality images](https://commons.wikimedia.org/wiki/Category:Quality_images)** | **Used** for the current build | Clean reference photographs that are degraded synthetically |
| Any local image directory | Supported by `source_loader` | Additional or replacement sources (e.g. DIV2K if its licence suits the use) |
| DIV2K | Not used | Licence is "academic research purpose only"; images are copyrighted by their owners. Not suitable as the default for a non-academic assessment. |
| COCO | Not used | Mixed per-image Flickr licences, and many images are themselves blurred, noisy or poorly exposed — unsuitable as *clean* references. |
| ImageNet | Not used | Access requires registration under non-commercial research terms; content quality is uncontrolled. |

**Why Commons "Quality images".** Each file in this category has passed a community review that explicitly
assesses technical quality (focus, exposure, noise, artefacts). Each file also carries machine-readable
licence and author metadata, so licensing and attribution can be recorded per image.

**Acquisition method** (`ml/data_engineering/acquisition.py`, CLI `ml/scripts/acquire_commons.py`):

1. Draw category members in the search API's **random order** (`generator=search`,
   `incategory:Quality_images`, `gsrsort=random`, 50 per request, ≥ 1 s between requests). The order is a fixed,
   server-defined pseudo-random permutation for a given query (a trial showed repeated requests return the
   same files), so requests page through it with `gsroffset`.
   An earlier design, a date-ordered listing from seeded start points, was abandoned after a trial: consecutive
   members are usually one prolific photographer's series, so the per-author cap left too few eligible files
   and the request volume triggered API rate limiting.
2. Keep **at most 2 files per author**.
3. Filter: JPEG/PNG only; original long side ≥ 1600 px; aspect ratio ≤ 2.4; licence in the allow-list
   `CC0`, `Public domain`, `CC BY x.y`, `CC BY-SA x.y`, including jurisdiction-ported variants such as
   `CC BY-SA 2.0 de`. Everything else (e.g. GFDL-only) is rejected.
4. Download the Wikimedia-rendered thumbnail at width 1920 px (a standard thumbnail size) with two
   concurrent workers and a generic client name. 1920 px is used rather than 1280 px even though it renders
   more slowly: downscaling 1920 → 1024 (factor 0.53) removes more of the thumbnail's own JPEG artefacts than
   1280 → 1024 (factor 0.8).
5. Write `metadata.jsonl` (per-file provenance: Commons page id, title, description URL, licence, licence URL,
   author, attribution string, original size and SHA-1, download URL, SHA-256 of the downloaded bytes) and
   `acquisition.json` (configuration, timestamps, rejection counts).

**Reproducibility of the source set.** The random order is defined by the server and cannot be seeded, and it
changes as Commons content and the search index change. The selection is therefore frozen in `metadata.jsonl`, and a copy is committed as
`ml/source_lists/wikimedia_commons_qi.jsonl`.
`acquire_commons --from-metadata <metadata.jsonl>` re-downloads exactly those files and verifies each one's
SHA-256, reporting any file that changed upstream. Everything after acquisition is deterministic.

## 2. Licensing and attribution

- Only openly licensed files are acquired (allow-list above). The licence of every source is stored in
  `sources.jsonl` and copied into every derived sample record (`source_license`, `source_license_url`,
  `source_attribution`).
- Degraded variants are *adaptations*. They are used locally for training and evaluation and are **not
  redistributed**: `ml/datasets/` is git-ignored. Nothing third-party is committed to the repository.
- If any source or derivative is ever redistributed (e.g. as a demo sample), it must carry its attribution
  string and, for CC BY-SA sources, be shared under the same licence.
- The dataset card lists the licence breakdown of the current build.
- The frozen source list `ml/source_lists/wikimedia_commons_qi.jsonl` **is** committed. It contains only
  provenance metadata (Commons page id, title, licence, author, attribution string, URLs, SHA-256), no image
  data, and it is what makes the source set reproducible from a clean clone.

## 3. Source image requirements

A candidate becomes a source only if it passes, in order (`source_loader.prepare_sources`):

| Check | Rule | Rejection reason |
|---|---|---|
| Readable | file can be read | `unreadable_file` |
| Unique bytes | SHA-256 not seen before (the first file in sorted order is kept) | `duplicate_bytes` |
| Format | magic bytes (not extension) ∈ {JPEG, PNG, WEBP, BMP, TIFF}; ≤ 50 MiB | `unknown_format`, `format_not_allowed`, `file_too_large` |
| Decodable | strict full decode, ≤ 60 MP (decompression-bomb guard); truncated files fail | `decode_failed` |
| Resolution | long side ≥ canonical size (1024 px); never upscaled | `long_side_too_small` |
| Shape | short side ≥ 480 px at canonical size; aspect ≤ 2.4 | `short_side_too_small`, `aspect_ratio_too_extreme` |
| Exposure | mean luma ∈ [60, 195]; ≤ 5 % pixels ≤ 2; ≤ 3 % pixels ≥ 253 | `mean_luminance_out_of_range`, `shadow_clipping`, `highlight_clipping` |
| Sharpness | max over a 4×4 tile grid of Laplacian variance ≥ 150 (guard only; §5.4) | `insufficient_sharpness` |
| Noise | noise σ estimated in the flattest 10 % of 16×16 cells ≤ 20 (guard only; §5.4) | `excessive_noise` |
| Colour | not grayscale (channels differ) | `grayscale` |
| Near-duplicate | 64-bit dHash differs from every kept source by > 6 bits | `near_duplicate` |

Screening is an *inclusion criterion*. It is applied to all candidates before splitting and never uses
labels. The measured screening statistics of every source (and of every rejected candidate) are stored in the
manifests.

**Canonicalisation.** Accepted images are EXIF-oriented, converted to RGB (alpha composited over white;
16-bit scaled to 8-bit), and downscaled with area interpolation so the long side is exactly 1024 px. This is
the same working resolution the inference pipeline will use, so a severity band means the same thing at
training and serving time. The result is stored losslessly as `prepared/sources/<source_id>.png`.

**Identity.** `source_id = "src_" + first 16 hex chars of SHA-256(original file bytes)`. Renaming or moving a
file does not change its identity. `group_id` is `commons-author:<normalised author>` for Commons sources
(or the sidecar's `group`). It defaults to the `source_id`.

## 4. Degradation algorithms

All operators are in `ml/data_engineering/degradations.py`. Each is a pure function of `(image, params)`,
and any randomness comes from a `seed` stored in `params`. A recorded operation list therefore reproduces a
sample exactly.

| Defect | Operator | Algorithm |
|---|---|---|
| blur | `gaussian_blur` | Gaussian PSF, σ in px, reflect-101 borders (`cv2.GaussianBlur`) |
| blur | `motion_blur` | Linear motion PSF of length L px at angle θ ∈ [0°, 180°), drawn with bilinear sub-pixel splatting, normalised |
| blur | `defocus_blur` | Uniform disk PSF of radius r px (4× supersampled edge), normalised |
| underexposure | `underexpose` | sRGB → linear light, × 2^−EV, → sRGB, round to 8 bits. Shadow detail is lost to quantisation as on a real camera. |
| overexposure | `overexpose` | sRGB → linear, × 2^+EV, **clip at 1.0**, → sRGB (sensor-like highlight clipping) |
| noise | `gaussian_noise` | Additive zero-mean Gaussian, σ on the 0–255 scale, independent per channel |
| noise | `salt_pepper_noise` | A fraction `density` of pixels set to 0 or 255 (all channels) |
| compression | `jpeg_compression` | Baseline JPEG encode/decode (libjpeg via OpenCV, 4:2:0 chroma) at quality q |
| corruption | `jpeg_truncation` | Encode at q = 92, cut the byte stream at `keep_fraction`, decode the remainder (missing blocks become mid-grey, as in real decoders) |
| corruption | `block_shuffle` | A fraction of aligned 32×32 blocks cyclically permuted (scrambled tile data) |
| corruption | `band_loss` | 1–3 horizontal bands replaced by black, mid-grey or random bytes |
| corruption | `channel_dropout` | One colour channel zeroed in a rectangle |
| — | `hflip` | Horizontal mirror (used only in benign variants; carries no label) |

**Corruption is data damage, not strong degradation.** A heavily blurred or very dark image is *severely
degraded* and receives severe blur / underexposure labels. It is **not** labelled as corrupted. The
`corruption` label is reserved for structural damage to the pixel data: missing data, scrambled blocks,
lost channels and garbage bytes. Smearing (repeating rows) was evaluated and excluded. On vertically
structured content a smeared band can be almost identical to the original, so its damaged area cannot be
measured reliably for labelling.

**Operation order** in multi-defect samples follows image formation: optics (blur) → exposure → sensor noise
→ encoding (compression).

## 5. Parameter ranges and severity bands

Bands are half-open intervals `[low, high)` at the canonical 1024-px resolution (`ml/configs/dataset.toml`).
The gap between "none" and "mild" is a deliberate **dead zone**: those values are never generated, so no
sample sits on an ambiguous boundary.

| Operator (parameter) | none | mild | moderate | severe |
|---|---|---|---|---|
| gaussian_blur (σ px) | [0, 0.4) | [1.0, 1.8) | [1.8, 3.5) | [3.5, 8.0) |
| motion_blur (length px) | [0, 2) | [5, 9) | [9, 17) | [17, 36) |
| defocus_blur (radius px) | [0, 1) | [2, 3) | [3, 6) | [6, 13) |
| underexpose (EV) | [0, 0.31) | [0.7, 1.3) | [1.3, 2.3) | [2.3, 4.0) |
| overexpose (EV) | [0, 0.31) | [0.7, 1.3) | [1.3, 2.0) | [2.0, 3.5) |
| gaussian_noise (σ, 0–255) | [0, 1) | [4, 8) | [8, 16) | [16, 40) |
| salt_pepper_noise (density) | [0, 0.0002) | [0.002, 0.006) | [0.006, 0.02) | [0.02, 0.08) |
| jpeg_compression (quality) | [88, 101) | [30, 46) | [15, 30) | [3, 15) |
| corruption (measured damaged-area fraction) | [0, 0.005) | [0.02, 0.10) | [0.10, 0.35) | [0.35, 1.01) |

Corruption targets are sampled within the band (capped at 0.8 of the image). The label, however, comes from
the **measured** damaged fraction: the share of 8×8 cells whose mean absolute difference from the
operation's input exceeds 20 grey levels. For truncation the comparison is against the fully decoded JPEG.

### 5.1 Variant plan per source

| Kind | Count | Content |
|---|---|---|
| clean | 1 | the prepared source, unchanged |
| benign | 1 | optional horizontal flip, exposure change ≤ 0.3 EV, JPEG quality 88–95. Every value is inside the "none" bands, so labels are all none. Teaches that minor processing is not a defect. |
| single | 5 | one per photometric defect (blur, underexposure, overexposure, noise, compression); severity uniform over {mild, moderate, severe}; operator chosen by configured weights |
| corruption | 1 | one corruption operator, target severity uniform over {mild, moderate, severe} |
| pair | 2 | two defects from a plausibility list (underexposure+noise, blur+noise, noise+compression, overexposure+compression, blur+underexposure, blur+compression), each severity uniform |
| compound | 1 | **severe degradation**: 3 of {blur, exposure (under *or* over), noise, compression}, each moderate or severe |

That gives 11 variants per source. Every variant differs in defect type or severity, which avoids inflating
the dataset with near-identical copies. Underexposure and overexposure are never combined. Corruption is
never mixed into pairs or compounds, so its label stays unambiguous.

### 5.2 Effect verification

After each operation the generator measures its effect against that operation's input. If the effect is
below a floor, the sample is **skipped** and written to `skipped_samples.jsonl`; it is never relabelled.

| Defect | Measurement | Floor (severity ≥ mild) |
|---|---|---|
| blur | Laplacian-variance ratio after/before | ≤ 0.8 |
| underexposure | mean-luma ratio | ≤ 0.85 |
| overexposure | mean-luma gain | ≥ 8 grey levels |
| noise | residual σ / requested σ (Gaussian); changed-pixel fraction / density (impulse) | ≥ 0.5 |
| compression | PSNR vs. input | ≤ 42 dB. This only guards against a no-op: JPEG at q = 92 already measures ≈ 38 dB on detailed images, so it is not a perceptual check. |
| corruption | measured damaged fraction | must fall inside a band ≥ mild |

### 5.3 Output format

All samples are stored in **one lossless format** (PNG by default; lossless WebP optional). If only the
compressed samples were stored as JPEG, the container format would itself reveal the label. For the same
reason, later phases must not use JPEG container metadata (e.g. quantisation tables) as a feature on this
dataset.

### 5.4 Noise and sharpness screening (decided by inspection)

The global Immerkær estimator also responds to fine texture, so sharp, detailed photographs read as "noisy".
Screening therefore uses `noise_sigma_flat`: the 10th-percentile estimate over 16×16 cells, which measures the
most texture-free regions.

On the Commons build, a threshold of 3.0 rejected 47 of 650 candidates. Visual inspection of 2×-magnified
flattest crops, sampled across σ = 3.0–18.0, showed that **every one** was frame-filling texture (foliage,
grass, stone, gravel, soil, carved relief), not sensor noise. A strict threshold would have removed exactly the
textured scenes a noise detector must learn *not* to flag. The threshold was raised to 20, where it only guards
against grossly noisy local sources; it rejects no Commons candidate. Noise control for clean references relies
on the Quality-images review, and each source's `noise_sigma_flat` is kept in `sources.jsonl` for later
analysis.

The sharpness floor (max tile Laplacian variance ≥ 150) is likewise a guard only: the softest accepted Commons
source measures far above it, so it rejected nothing. Both decisions use source statistics and inspection,
never model results.

## 6. Label definitions

Labels are computed only by `ml/data_engineering/labeling.py`, only from the recorded operations.

- **Per-defect severity** `labels[d] ∈ {0 none, 1 mild, 2 moderate, 3 severe}` for
  `d ∈ {blur, underexposure, overexposure, noise, compression, corruption}`. It is the maximum severity of
  the operations producing `d`. An operation's severity is the band containing its parameter, or its measured
  damaged fraction for corruption. Values outside every band raise an error.
- **Multi-label presence**: `defects_present = [d | labels[d] ≥ 1]`. Each defect is an independent target.
- **Overall quality class**:

| Class | Condition |
|---|---|
| `DEFECTIVE` | corruption ≥ mild, **or** any defect severe, **or** ≥ 2 defects at moderate or worse |
| `DEGRADED` | not DEFECTIVE, and at least one defect ≥ mild |
| `ACCEPTABLE` | every defect none |

**Scope of "potential visual defects".** The dataset labels the six defects above and nothing else. It has
no labels for semantic or physical defects (scratches, stains, sensor dust, lens flare, missing objects),
and none will be invented. Localised measurements such as regional clipping, regional blur and colour cast
are planned as rule-based observations at inference time (see `ml-strategy.md` §2). They are not dataset
labels.

## 7. Metadata schema

Manifests are JSON Lines, sorted by id, written in canonical form (sorted keys), so identical content gives
identical bytes. Schemas are enforced by `ml/data_engineering/metadata.py`.

**`manifests/sources.jsonl`**: `source_id`, `group_id`, `source_dataset`, `original_id`, `original_filename`,
`license`, `license_url`, `attribution`, `original_sha256`, `original_format`, `original_width`,
`original_height`, `prepared_path`, `prepared_sha256`, `width`, `height`, `dhash`, `screening` (measured
statistics), `split`.

**`manifests/samples.jsonl`**: `sample_id` (`<source_id>-vNN`), `source_id`, `group_id`, `source_dataset`,
`source_original_id`, `source_filename`, `source_license`, `source_license_url`, `source_attribution`,
`split`, `variant_index`, `variant_kind`, `operations` (list of `{op, defect, params, severity, label_basis,
measured}`), `labels`, `defects_present`, `overall_quality`, `master_seed`, `sample_seed`, `width`, `height`,
`image_format`, `file_size_bytes`, `file_sha256`, `relative_path`, `verification`, `generator_version`,
`config_sha256`.

`label_basis` is `parameter_band` or `measured_damaged_fraction`. It records *how* the label was derived.
Degradation parameters are ground truth of generation, not model predictions, and later phases must never
present them as predictions.

Other files: `rejected_sources.jsonl`, `skipped_samples.jsonl`, `pipeline_config.json` (the fully resolved
configuration), `prepare_state.json` and `generation_state.json` (timestamps, counts, fingerprints, library
versions), and `validation_report.json`.

## 8. Dataset split methodology

1. Splitting happens in `prepare_dataset`, on **source images**, before any variant exists.
2. Unit of assignment: `group_id`. For Commons this is the author, because the same photographer often
   contributes several images of the same place.
3. Groups are sorted, then shuffled with `master_seed`. Each group goes to the split with the largest
   remaining deficit against the target image count (70 / 15 / 15).
4. Every variant inherits its source's split and is written under `generated/<split>/`.

## 9. Leakage prevention

| Risk | Control | Verified by |
|---|---|---|
| Variants of one source in two splits | split assigned per source, inherited by variants | `cross_partition_leakage` check; tests |
| Same photographer / scene across splits | group-aware split by author; ≤ 2 images per author at acquisition | `cross_partition_leakage` (group level) |
| Duplicate or near-duplicate sources | SHA-256 and dHash (≤ 6 bits) de-duplication before splitting | `duplicate_source_images`, near-duplicates across splits |
| Container format reveals label | single lossless format for all samples | §5.3 |
| Tuning on test | screening thresholds and bands are set from source statistics and visual inspection, never from model results. The test split is reserved for final evaluation in Phase 3. | process rule (`quality-standards.md`) |

`validate_dataset` fails the dataset if any source or group appears in more than one split, if a sample's split
differs from its source's, or if near-duplicate sources sit in different splits.

## 10. Reproduction commands

From the repository root, on Windows PowerShell (use `.venv/bin/python` on Linux/macOS):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r ml/requirements.txt

# 1. Acquire sources (network; polite rate limit; roughly 40-60 min for 650 images)
.venv\Scripts\python -m ml.scripts.acquire_commons --out ml/datasets/source/wikimedia_commons_qi --count 650
#    ...or reproduce the committed selection exactly (recommended):
# .venv\Scripts\python -m ml.scripts.acquire_commons --out ml/datasets/source/wikimedia_commons_qi --from-metadata ml/source_lists/wikimedia_commons_qi.jsonl

# 2. Screen, de-duplicate, canonicalise and split (writes manifests/pipeline_config.json)
.venv\Scripts\python -m ml.scripts.prepare_dataset --source wikimedia_commons_qi=ml/datasets/source/wikimedia_commons_qi

# 3. Generate degraded variants (parallel; resumable; deterministic)
.venv\Scripts\python -m ml.scripts.generate_degradations --workers 16

# 4. Validate (exit code 1 on any failed check)
.venv\Scripts\python -m ml.scripts.validate_dataset --workers 16

# 5. Summary report and dataset card (committed)
.venv\Scripts\python -m ml.scripts.dataset_report

# Tests (synthetic fixtures; no dataset or network needed)
.venv\Scripts\python -m pytest
```

Configuration is changed only through `prepare_dataset`: `--seed`, `--split TRAIN VAL TEST`,
`--canonical-long-side`, `--output-format png|webp`, `--severity-levels 1,2,3`, `--config other.toml`, or any
key with `--set section.key=value` (e.g. `--set variants.pairs=3`). Additional local sources:
`--source name=path` (repeatable). A local folder can carry a `metadata.jsonl` sidecar with `file`,
`original_id`, `license`, `license_url`, `attribution` and `group` per image.

**Determinism.** Every sample's randomness derives from `SHA-256(master_seed : source_id : variant_index)`,
so results are independent of worker count, processing order and the presence of other sources. Re-running
`generate_degradations` reuses files whose SHA-256 still matches the manifest and regenerates missing ones
identically. A changed configuration or source manifest changes the fingerprint, and the generator then
refuses to run without `--force`. Byte-identical output is guaranteed for the same library versions (recorded
in `generation_state.json`). Different libjpeg/zlib builds may change encoded bytes.

## 11. Known limitations

1. **Synthetic degradation is not real-world evidence.** The operators approximate optics, exposure, sensor
   noise and encoding. They do not reproduce lens aberrations, rolling shutter, ISP denoising and sharpening,
   HDR tone mapping, mixed lighting or signal-dependent sensor noise. Performance on this dataset is an upper
   bound and must not be reported as real-world accuracy.
2. **Source bias.** Commons Quality images are well-composed, mostly daylight photographs by enthusiasts,
   skewed toward European architecture, landscapes, nature and objects. People, indoor low-light scenes,
   documents, screenshots, medical, industrial and satellite imagery are under-represented or absent.
3. **Screening bias.** Clean references exclude dark (low-key), bright (high-key), heavily clipped and
   grayscale images (rejection counts in the dataset card). The model will have seen few clean examples of these
   scene types, and may flag intentional low-key or high-key photographs as exposure defects.
4. **Residual source imperfections.** Noise screening is deliberately loose (§5.4). A clean reference may
   contain faint real noise or mild residual blur, so "none" means "no *added* defect beyond community-reviewed
   source quality".
5. **Source processing.** Sources are Wikimedia-rendered JPEG thumbnails (resampling may include mild
   sharpening), not camera originals. Downscaling to 1024 px reduces, but does not remove, residual JPEG
   artefacts in "clean" references.
6. **Intentional blur.** Shallow depth of field (bokeh) in clean sources is labelled "no blur". Global blur
   labels describe the generated degradation, not the photographer's intent.
7. **Severity bands are engineering definitions,** set by visual inspection at 1024 px. They are not
   calibrated against human perceptual judgements.
8. **Corruption realism.** The four corruption patterns are simplified models of transfer and storage
   failures.
9. **Class balance.** Severity levels are not equally frequent. Compound variants use only moderate and severe
   levels, so *mild* is structurally less common for the photometric defects. The current build triggers a
   validation warning where the ratio exceeds 2.0 (validation/blur and test/overexposure; values in the dataset
   card). Corruption has one variant per source and is therefore the rarest defect, and its severities follow
   the *measured* damage, so they are not uniform. These imbalances are reported, not corrected by editing data;
   training must handle them (e.g. class weighting) and per-class metrics must be reported.
10. **Scale.** Several hundred sources give a dataset suitable for feature-based classifiers. It is too small
   to support claims about large neural models. Group-level splitting also means the validation and test
   splits contain relatively few independent photographers.
