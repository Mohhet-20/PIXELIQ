"""Directional checks: each feature family responds to its degradation in the expected direction.

Assertions compare a degraded image with its own clean original (or order severities) instead of
pinning absolute values, so they test the physics of the measurement without being brittle.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ml.data_engineering import degradations as deg
from ml.features import extract_features_from_array

from .conftest import synthetic_image


def measure(image: np.ndarray) -> dict[str, float]:
    result = extract_features_from_array(image)
    assert result.ok and result.features is not None, result.error
    return result.features


@pytest.fixture(scope="module")
def photo() -> np.ndarray:
    return synthetic_image(21, height=384, width=512)


@pytest.fixture(scope="module")
def clean(photo: np.ndarray) -> dict[str, float]:
    return measure(photo)


def textured_half(seed: int = 3) -> np.ndarray:
    """Clean image: strong isotropic fine texture on the left half, smooth gradient on the right."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:256, 0:384]
    base = 90.0 + 60.0 * xx / 384 + 20.0 * yy / 256
    texture = cv2.GaussianBlur(rng.normal(0, 1, (256, 384)), (0, 0), 0.8)
    base[:, :192] += 60.0 * texture[:, :192] / texture.std()
    gray = np.clip(np.rint(base), 0, 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


# ------------------------------------------------------------------------------------------- sharpness


def test_blur_lowers_sharpness_monotonically(photo: np.ndarray, clean: dict[str, float]) -> None:
    mild, severe = measure(deg.gaussian_blur(photo, 1.0)), measure(deg.gaussian_blur(photo, 4.0))
    for key in ("sharp_laplacian_var", "sharp_tenengrad_mean", "sharp_gradient_p99", "sharp_hf_energy_ratio",
                "sharp_laplacian_var_norm", "sharp_tile_max", "contrast_local_mean"):
        assert clean[key] > mild[key] > severe[key], key
    assert clean["sharp_edge_density"] > severe["sharp_edge_density"]


@pytest.mark.parametrize("operation", [
    lambda im: deg.motion_blur(im, 15, 30.0),
    lambda im: deg.defocus_blur(im, 5),
])
def test_motion_and_defocus_blur_lower_sharpness(photo: np.ndarray, clean: dict[str, float], operation: object) -> None:
    blurred = measure(operation(photo))  # type: ignore[operator]
    for key in ("sharp_laplacian_var", "sharp_tenengrad_mean", "sharp_hf_energy_ratio", "sharp_multiscale_ratio"):
        assert blurred[key] < clean[key], key


def test_localized_blur_shows_in_tile_spread(photo: np.ndarray, clean: dict[str, float]) -> None:
    partly = photo.copy()
    partly[:, : photo.shape[1] // 2] = deg.gaussian_blur(photo, 4.0)[:, : photo.shape[1] // 2]
    features, everywhere = measure(partly), measure(deg.gaussian_blur(photo, 4.0))
    assert features["sharp_tile_min"] < clean["sharp_tile_min"]
    # The sharp half keeps its sharp tiles: the maximum stays well above a uniformly blurred image.
    assert features["sharp_tile_max"] > 3 * everywhere["sharp_tile_max"]


# -------------------------------------------------------------------------------------------- exposure


def test_underexposure(photo: np.ndarray, clean: dict[str, float]) -> None:
    dark = measure(deg.underexpose(photo, 2.0))
    assert dark["lum_mean"] < clean["lum_mean"] and dark["lum_p95"] < clean["lum_p95"]
    assert dark["lum_p05"] < clean["lum_p05"]
    assert measure(deg.underexpose(photo, 3.0))["lum_dark_fraction"] > clean["lum_dark_fraction"]
    # Exposure is multiplicative in linear light: -2 stops lowers the log-average key by about 2 EV.
    assert -2.5 < dark["exposure_key_ev"] - clean["exposure_key_ev"] < -1.5


def test_overexposure(photo: np.ndarray, clean: dict[str, float]) -> None:
    bright = measure(deg.overexpose(photo, 2.0))
    assert bright["lum_mean"] > clean["lum_mean"] and bright["exposure_key_ev"] > clean["exposure_key_ev"]
    assert bright["exposure_highlight_clip_fraction"] > clean["exposure_highlight_clip_fraction"]
    assert bright["lum_bright_fraction"] > clean["lum_bright_fraction"]
    assert bright["hist_skewness"] < clean["hist_skewness"]  # mass piles up at the top of the range


def test_localized_clipping_is_visible_regionally_but_small_globally(photo: np.ndarray) -> None:
    patched = photo.copy()
    patched[:96, :128] = 255  # exactly one tile of the 4x4 grid
    features = measure(patched)
    assert features["region_highlight_clip_tile_max"] == 1.0
    assert features["exposure_highlight_clip_fraction"] < 0.1
    assert features["region_lum_tile_max"] == 255.0


# ----------------------------------------------------------------------------------------------- noise


def test_flat_image_noise_estimate_is_close_to_true_sigma() -> None:
    flat = np.full((256, 256, 3), 128, np.uint8)
    noisy = measure(deg.gaussian_noise(flat, 10.0, seed=1))
    luma_sigma = 10.0 * float(np.sqrt(0.299**2 + 0.587**2 + 0.114**2))  # independent per-channel noise
    assert noisy["noise_sigma_flat_p10"] == pytest.approx(luma_sigma, rel=0.25)
    assert noisy["noise_sigma_global"] == pytest.approx(luma_sigma, rel=0.15)
    assert noisy["noise_chroma_sigma_flat"] > 3.0


def test_gaussian_noise_raises_every_noise_estimate(photo: np.ndarray, clean: dict[str, float]) -> None:
    noisy = measure(deg.gaussian_noise(photo, 8.0, seed=2))
    for key in ("noise_sigma_global", "noise_sigma_flat_p10", "noise_sigma_cells_p50", "noise_mad_residual",
                "noise_chroma_sigma_flat"):
        assert noisy[key] > clean[key], key


def test_texture_is_not_counted_as_noise() -> None:
    textured = measure(textured_half())
    smooth_noisy = measure(deg.gaussian_noise(np.repeat(np.full((256, 384), 140, np.uint8)[:, :, None], 3, axis=2),
                                              4.0, seed=4))
    # Fine texture dominates the Laplacian and also inflates the whole-image and median-cell estimators ...
    assert textured["sharp_laplacian_var"] > smooth_noisy["sharp_laplacian_var"]
    assert textured["noise_sigma_global"] > smooth_noisy["noise_sigma_global"]
    assert textured["noise_sigma_cells_p50"] > smooth_noisy["noise_sigma_cells_p50"]
    # ... but the flat-area estimators still rank the clean textured image as less noisy.
    for key in ("noise_sigma_flat_p10", "noise_mad_residual"):
        assert textured[key] < 0.5 * smooth_noisy[key], key
    # Adding noise to the textured image is detected by the flat-area estimator.
    textured_noisy = measure(deg.gaussian_noise(textured_half(), 4.0, seed=5))
    assert textured_noisy["noise_sigma_flat_p10"] > textured["noise_sigma_flat_p10"] + 1.0


def test_salt_and_pepper_raises_impulse_fraction(photo: np.ndarray, clean: dict[str, float]) -> None:
    noisy = measure(deg.salt_pepper_noise(photo, 0.02, seed=3))
    assert noisy["noise_impulse_fraction"] > clean["noise_impulse_fraction"] + 0.01
    assert noisy["noise_impulse_fraction"] < 0.05


# ----------------------------------------------------------------------------------------- compression


def test_jpeg_blocking_increases_with_compression(photo: np.ndarray, clean: dict[str, float]) -> None:
    light, heavy = measure(deg.jpeg_compression(photo, 90)), measure(deg.jpeg_compression(photo, 15))
    assert heavy["compression_blockiness_mean"] > light["compression_blockiness_mean"]
    assert heavy["compression_blockiness_mean"] > clean["compression_blockiness_mean"] + 0.1
    assert heavy["compression_blockiness_h"] > 1.1 and heavy["compression_blockiness_v"] > 1.1


def test_blockiness_does_not_depend_on_grid_phase(photo: np.ndarray) -> None:
    heavy = deg.jpeg_compression(photo, 15)
    aligned = measure(heavy)["compression_blockiness_mean"]
    shifted = measure(np.ascontiguousarray(heavy[3:, 5:]))["compression_blockiness_mean"]
    assert shifted == pytest.approx(aligned, rel=0.1)


# ------------------------------------------------------------------------------------------ corruption


def test_grey_band_is_measured_as_uniform_midtone_rows(photo: np.ndarray, clean: dict[str, float]) -> None:
    damaged = photo.copy()
    damaged[200:296] = 128
    features = measure(damaged)
    assert clean["corrupt_uniform_midtone_row_fraction"] == 0.0
    assert features["corrupt_uniform_midtone_row_fraction"] == pytest.approx(96 / 384)
    assert features["corrupt_longest_uniform_run"] == pytest.approx(96 / 384)
    assert features["corrupt_constant_midtone_block_fraction"] > 0.2


def test_truncated_jpeg_decoded_tolerantly_is_measured_as_damaged(photo: np.ndarray,
                                                                  clean: dict[str, float]) -> None:
    damaged, _ = deg.jpeg_truncation(photo, 92, 0.5)
    features = measure(damaged)
    assert features["corrupt_uniform_row_fraction"] > clean["corrupt_uniform_row_fraction"] + 0.1


def test_garbage_band_and_block_shuffle_raise_jump_ratios(photo: np.ndarray, clean: dict[str, float]) -> None:
    garbage, _ = deg.band_loss(photo, 0.1, 1, "garbage", seed=1)
    shuffled, _ = deg.block_shuffle(photo, 0.3, 32, seed=1)
    garbage_features, shuffled_features = measure(garbage), measure(shuffled)
    assert garbage_features["corrupt_row_activity_jump_ratio"] > 2 * clean["corrupt_row_activity_jump_ratio"]
    assert garbage_features["corrupt_row_jump_ratio"] > clean["corrupt_row_jump_ratio"]
    assert shuffled_features["corrupt_col_jump_ratio"] > clean["corrupt_col_jump_ratio"]


def test_channel_dropout_raises_dead_channel_fraction(photo: np.ndarray, clean: dict[str, float]) -> None:
    damaged, _ = deg.channel_dropout(photo, 0.25, 1, seed=1)
    features = measure(damaged)
    assert features["corrupt_dead_channel_fraction"] > clean["corrupt_dead_channel_fraction"] + 0.1


def test_dark_image_is_not_a_dead_channel() -> None:
    dark = np.full((128, 128, 3), 10, np.uint8)
    dark[:, :, 2] = 0
    assert measure(dark)["corrupt_dead_channel_fraction"] == 0.0


# ------------------------------------------------------------------------------------ contrast & colour


def test_reduced_contrast(photo: np.ndarray, clean: dict[str, float]) -> None:
    flat = np.clip(np.rint(0.4 * photo.astype(np.float64) + 0.6 * 128), 0, 255).astype(np.uint8)
    features = measure(flat)
    for key in ("contrast_rms", "contrast_range_p05_p95", "contrast_range_p01_p99", "contrast_michelson_p05_p95",
                "contrast_local_mean"):
        assert features[key] < clean[key], key


def test_colour_features(photo: np.ndarray, clean: dict[str, float]) -> None:
    gray = measure(np.repeat(photo[:, :, 1:2], 3, axis=2))
    assert gray["color_saturation_mean"] == gray["color_colorfulness"] == gray["noise_chroma_sigma_flat"] == 0.0
    tinted = photo.astype(np.int16)
    tinted[:, :, 2] += 40
    tinted_features = measure(np.clip(tinted, 0, 255).astype(np.uint8))
    assert tinted_features["color_cast"] > clean["color_cast"]
    assert clean["color_colorfulness"] > 0.0


# ---------------------------------------------------------- corruption: targeted cases and confounders
# The corruption features are measurements of structure, not corruption detectors. The tests below pin
# both what they capture and which ordinary content triggers them (documented in feature-extraction.md).


def _gradient_sky(height: int = 256, width: int = 384) -> np.ndarray:
    """Cloudless sky: brightness changes only from top to bottom, so every row is constant."""
    yy = np.mgrid[0:height, 0:width][0]
    return np.stack([60 + yy * 40 // height, 120 + yy * 40 // height, 200 + yy * 30 // height], 2).astype(np.uint8)


def test_black_fill_band(photo: np.ndarray, clean: dict[str, float]) -> None:
    damaged = photo.copy()
    damaged[200:264] = 0
    features = measure(damaged)
    assert features["corrupt_uniform_row_fraction"] == pytest.approx(64 / 384)
    assert features["corrupt_longest_uniform_run"] == pytest.approx(64 / 384)
    assert features["corrupt_uniform_midtone_row_fraction"] == 0.0  # black is excluded from the mid-tone variant
    assert features["corrupt_row_jump_ratio"] > 3 * clean["corrupt_row_jump_ratio"]


def test_block_shuffle_on_smooth_content_raises_row_and_column_jumps() -> None:
    yy, xx = np.mgrid[0:256, 0:384]
    smooth = np.stack([40 + xx * 150 // 384, 60 + yy * 150 // 256, 120 + (xx + yy) * 80 // 640], 2).astype(np.uint8)
    clean_features = measure(smooth)
    shuffled = measure(deg.block_shuffle(smooth, 0.3, 32, seed=1)[0])
    assert shuffled["corrupt_row_jump_ratio"] > 2 * clean_features["corrupt_row_jump_ratio"]
    assert shuffled["corrupt_col_jump_ratio"] > 2 * clean_features["corrupt_col_jump_ratio"]
    # Shuffled 32-px blocks lie on the 8-px grid: the blockiness measurement responds too (documented confound).
    assert shuffled["compression_blockiness_mean"] > clean_features["compression_blockiness_mean"]


def test_block_shuffle_on_edge_rich_content_is_seen_mainly_in_rows(photo: np.ndarray,
                                                                    clean: dict[str, float]) -> None:
    for seed in (1, 2, 3):
        shuffled = measure(deg.block_shuffle(photo, 0.3, 32, seed=seed)[0])
        assert shuffled["corrupt_row_jump_ratio"] > 1.5 * clean["corrupt_row_jump_ratio"]
    # The column ratio is a maximum over columns: strong natural vertical edges already set it, so it does not
    # reliably increase here (dataset: 91 % of block-shuffle pairs increase). No assertion of detection.


def test_smooth_sky_triggers_uniform_row_and_constant_block_measurements() -> None:
    features = measure(_gradient_sky())
    assert features["corrupt_uniform_midtone_row_fraction"] == 1.0
    assert features["corrupt_constant_midtone_block_fraction"] == 1.0
    assert features["corrupt_row_jump_ratio"] < 2.0  # no abrupt change: jump ratios stay low


def test_abrupt_natural_edges_trigger_jump_ratios() -> None:
    yy, xx = np.mgrid[0:256, 0:384]
    horizon = np.zeros((256, 384, 3), np.int64)
    horizon[:128] = (170, 190, 215)
    horizon[128:] = (40, 70, 110)
    horizon += ((xx + yy) % 5 - 2)[:, :, None]
    facade = np.full((256, 384, 3), 150, np.uint8)
    facade[::32] = 60
    facade[1::32] = 60
    damaged_band = measure(np.where((yy >= 120)[:, :, None] & (yy < 136)[:, :, None], 0, horizon).astype(np.uint8))
    for image in (horizon.astype(np.uint8), facade):
        # A sea horizon or repeated ledges produce jump ratios in the range of a lost band (> 10).
        assert measure(image)["corrupt_row_jump_ratio"] > 10.0
    assert damaged_band["corrupt_row_jump_ratio"] > 10.0


def test_blue_sky_reads_as_a_dead_red_channel() -> None:
    sky = _gradient_sky()
    sky[:, :, 0] = 0  # deep blue sky: red is genuinely near zero, nothing is missing
    assert measure(sky)["corrupt_dead_channel_fraction"] == 1.0
