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
- **Localisation was not measured.** The training degradations cover the whole image and no labelled images
  with local defects exist. The synthetic tests show that a pure black patch is flagged in its own tile only,
  which checks the mechanics, not real-world accuracy.

## 4. How the result and the UI present them

- `regions.source` is `"measurement"`. Each flag gives the rule, tile, value and threshold. `regions.notes`
  states the limits above. Results stored before this feature have `regions: null` and still load.
- If the maps cannot be computed, the analysis is still returned, with `regions: null`, and a warning is logged.
- The UI's "Regional measurements" panel shades the 4 × 4 grid (one blue hue; darker = higher, scaled to the
  1st–99th percentile of clean-training tiles, log scale for sharpness and noise) over the uploaded image,
  outlines unusual tiles in red with a "!" mark, lists them in text with a neutral "Unusual" label, and offers
  every value in a table. It never calls a tile a defect.
