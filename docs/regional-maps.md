# PIXELIQ — Regional measurement maps

Every analysis also returns `regions`: five measurements per tile of a 4 × 4 grid, and the tiles whose
measurement is beyond a threshold set on clean training images. They help a reader see *where* in the image
a measurement is high or low. They are **measurements, not model outputs**, and **not a learned localisation
of defects**.

## 1. What is measured

The Phase 2 feature engine already measures these tiles and keeps only aggregates (for example
`sharp_tile_min`). `ml/regional/maps.py` returns the per-tile values, computed with the same helpers and
constants at analysis resolution (long side ≤ 1024 px).

| Map | Unit | Per tile | Relation to the 60 features |
|---|---|---|---|
| `sharpness` | luma² | Laplacian variance of Y' | min / median / max = `sharp_tile_min` / `_median` / `_max` |
| `brightness` | luma (0–255) | mean Y' | min / max / std = `region_lum_tile_min` / `_max` / `_std` |
| `highlight_clip` | fraction | pixels with a channel ≥ 253 | max = `region_highlight_clip_tile_max` |
| `shadow_clip` | fraction | pixels with R, G and B ≤ 2 | max = `region_shadow_clip_tile_max` |
| `noise` | luma | 10th percentile of the Immerkaer σ over 16 × 16 cells | per-tile version of `noise_sigma_flat_p10` |

`ml/tests/test_regional.py` checks that those aggregates equal the model's features exactly. The maps are
not model inputs: the feature schema (1.0.0, fingerprint `4954989d…1119`) and the frozen model are unchanged,
and `backend/tests/test_regional_api.py` checks that the model outputs are identical with and without the maps.
Computing them takes about 12–19 ms per image.

## 2. "Unusual region" flags

`ml/reference/regional.py` defines six rules. A *low* rule looks at the darkest/flattest tile, a *high* rule
at the brightest/most clipped/noisiest tile.

| Rule | Map | Direction | Threshold | Related defect |
|---|---|---|---|---|
| `low_detail` | sharpness | low | 0.609 | blur |
| `dark_region` | brightness | low | 13.57 | underexposure |
| `bright_region` | brightness | high | 245.4 | overexposure |
| `clipped_highlights` | highlight_clip | high | 0.973 | overexposure |
| `crushed_shadows` | shadow_clip | high | 0.115 | underexposure |
| `noisy_region` | noise | high | 22.88 | noise |

**Threshold.** For each of the 844 clean training images (no applied degradation), take the image's tile
minimum (low rule) or maximum (high rule). The threshold is the 1st or 99th percentile of those values,
rounded to an observed value on the safe side. A tile is flagged when its value is strictly beyond the
threshold. So each rule flags 0.9 % of clean training images. No test-split image was used.

Built by `python -m ml.scripts.build_regional_reference` into `ml/artifacts/reference/regional_reference.json`.
The service refuses to start if that file is missing, has another format version or grid, was built for
another feature fingerprint, or its rules do not match the code.

## 3. How well the flags work (validation split)

From `ml/reports/regional_reference.md` (989 validation images):

- **False alarms.** At least one rule fires on 4.5 % of clean training and 3.3 % of the 180 clean validation
  images (`clipped_highlights` alone 2.8 %: clean scenes with bright skies).
- **Degraded images.** Share with at least one flagged tile: overexposure 48 %, corruption 30 %, blur 24 %,
  underexposure 23 %, compression 16 %, noise 9 %. Most degraded images are **not** flagged; the flags are far
  less sensitive than the model's presence heads and are not a substitute for them.
- **Localisation on synthetic local defects** (section 3a). No labelled real images with local defects
  exist, so localisation was measured on defects placed in known tiles.

## 3a. Localisation on synthetic local defects (`ml/reports/localization.md`)

`backend/scripts/localization_eval.py` puts one degradation into a known, tile-aligned patch of each of the 90
clean validation images (1 tile or a 2 × 2 block; moderate and severe strengths from the generator's bands;
blur, darkening, brightening, noise) and analyses the result with the deployed `Analyzer`. It also uses the 89
corruption-only validation variants, whose damaged tiles are known from the clean variant. Nothing was tuned.

- **The maps localise.** The related map's most extreme tile (least sharp for blur, darkest or brightest for
  exposure, noisiest for noise) lies inside the patch in 61–100 % of images, against chance of 6 % (1 tile)
  or 25 % (2 × 2). For severe patches: blur 99–100 %, underexposure 86–96 %, overexposure 86–96 %, noise 94 %.
- **The flags are conservative.** A related-rule flag lands in the patch in 0–42 % of images (tile recall
  0–37 %), and never in an untouched tile (0 % with or without the patch). The thresholds sit at the 1st/99th
  percentile of clean images' most extreme tile, so a local defect must be more extreme than any clean
  scene's darkest, brightest, flattest or noisiest tile. The noise rule never fires: severe noise
  (σ 25 per channel) is about σ 17 in luma, below the 22.9 threshold that textured clean tiles reach.
- **Corruption** has no dedicated rule. Band loss (65 %) and JPEG truncation (81 %) are flagged in a damaged
  tile, through the uniform grey or black areas they leave; block shuffle and channel dropout never are.
- **Reading.** The shaded maps show where a degradation is; the red "unusual" outlines are reliable when they
  appear (no false placements in this test) but miss most local defects. Neither is a learned detector, and
  the evidence is synthetic: real local defects (a smudge, a blown window) were not measured.

## 3b. Experiment: flags relative to the rest of the image (`ml/reports/localization_relative.md`)

An alternative was tested and **not adopted**. It flags a tile that is more than *k* robust standard deviations
from the image's other 15 tiles, with *k* chosen on train images only so that at most 5 % of clean train
images get a flag, and was evaluated once on the same validation patches as §3a. The adoption rule, fixed
before the run, needed at least 15 points more hits for every defect with at most 5 % clean false flags.

| Defect | Deployed flags: hit / clean false flags | Relative flags: hit / clean false flags |
|---|---|---|
| blur | 13 % / 0 % | 29 % / 3 % |
| underexposure | 9 % / 0 % | 11 % / 3 % |
| overexposure | 24 % / 0 % | 11 % / 1 % |
| noise | 0 % / 0 % | 29 % / 8 % |

Relative flags help with blur and noise but are worse for overexposure, barely change underexposure, and the
noise rule exceeds the false-flag budget on validation (8 %). The deployed flags stay unchanged. Neither kind of
flag comes close to map pointing (82–98 % of patches), which needs no threshold; the UI already shades the maps.

## 4. How the result and the UI present them

- `regions.source` is `"measurement"`. Each flag gives the rule, tile, value and threshold. `regions.notes`
  states the limits above. Results stored before this feature have `regions: null` and still load.
- If the maps cannot be computed, the analysis is still returned, with `regions: null`, and a warning is logged.
- The UI's "Regional measurements" panel shades the 4 × 4 grid (one blue hue; darker = higher, scaled to the
  1st–99th percentile of clean-training tiles, log scale for sharpness and noise) over the uploaded image,
  outlines unusual tiles in red with a "!" mark, lists them in text with a neutral "Unusual" label, and offers
  every value in a table. It never calls a tile a defect.
