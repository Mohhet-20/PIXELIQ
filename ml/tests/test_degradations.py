from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ml.data_engineering import degradations as d
from ml.data_engineering.measurements import damaged_fraction, gray, laplacian_variance, psnr

OPERATION_CASES: list[tuple[str, dict[str, Any]]] = [
    ("gaussian_blur", {"sigma": 2.0}),
    ("motion_blur", {"length": 11, "angle_deg": 33.0}),
    ("defocus_blur", {"radius": 4}),
    ("underexpose", {"stops": 1.5}),
    ("overexpose", {"stops": 1.5}),
    ("gaussian_noise", {"sigma": 10.0, "seed": 3}),
    ("salt_pepper_noise", {"density": 0.01, "seed": 3}),
    ("jpeg_compression", {"quality": 20}),
    ("jpeg_truncation", {"quality": 92, "keep_fraction": 0.6, "target_fraction": 0.4}),
    ("block_shuffle", {"target_fraction": 0.3, "block": 16, "seed": 3}),
    ("band_loss", {"target_fraction": 0.2, "bands": 2, "fill": "black", "seed": 3}),
    ("channel_dropout", {"target_fraction": 0.2, "channel": 1, "seed": 3}),
    ("hflip", {}),
]


@pytest.mark.parametrize(("op", "params"), OPERATION_CASES)
def test_every_operation_preserves_shape_and_dtype(rgb_image: np.ndarray, op: str, params: dict[str, Any]) -> None:
    out, _ = d.apply_operation(rgb_image, op, params)
    assert out.shape == rgb_image.shape
    assert out.dtype == np.uint8
    assert not np.array_equal(out, rgb_image)


@pytest.mark.parametrize(("op", "params"), OPERATION_CASES)
def test_every_operation_is_deterministic(rgb_image: np.ndarray, op: str, params: dict[str, Any]) -> None:
    first, _ = d.apply_operation(rgb_image, op, params)
    second, _ = d.apply_operation(rgb_image, op, params)
    assert np.array_equal(first, second)


def test_apply_operation_rejects_unknown(rgb_image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="unknown operation"):
        d.apply_operation(rgb_image, "sharpen", {})


@pytest.mark.parametrize("op,key,values", [
    ("gaussian_blur", "sigma", [1.0, 2.5, 6.0]),
    ("defocus_blur", "radius", [2, 4, 9]),
])
def test_blur_reduces_sharpness_monotonically(rgb_image: np.ndarray, op: str, key: str, values: list[float]) -> None:
    sharpness = [laplacian_variance(gray(rgb_image))]
    for value in values:
        out, _ = d.apply_operation(rgb_image, op, {key: value})
        sharpness.append(laplacian_variance(gray(out)))
    assert sharpness == sorted(sharpness, reverse=True)


def test_motion_blur_reduces_sharpness(rgb_image: np.ndarray) -> None:
    out = d.motion_blur(rgb_image, 15, 0.0)
    assert laplacian_variance(gray(out)) < 0.5 * laplacian_variance(gray(rgb_image))


@pytest.mark.parametrize("length,angle", [(5, 0.0), (9, 45.0), (20, 97.5), (35, 180.0)])
def test_motion_kernel_is_normalised(length: int, angle: float) -> None:
    kernel = d.motion_kernel(length, angle)
    assert kernel.shape[0] % 2 == 1
    assert kernel.sum() == pytest.approx(1.0)
    assert (kernel >= 0).all()


@pytest.mark.parametrize("radius", [1, 3, 12])
def test_disk_kernel_is_normalised_and_symmetric(radius: int) -> None:
    kernel = d.disk_kernel(radius)
    assert kernel.sum() == pytest.approx(1.0)
    assert np.allclose(kernel, kernel.T) and np.allclose(kernel, kernel[::-1])


def test_zero_exposure_shift_is_identity_for_all_values() -> None:
    every_value = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    assert np.array_equal(d.exposure_shift(every_value, 0.0), every_value)


def test_srgb_transfer_round_trip() -> None:
    values = np.linspace(0.0, 1.0, 101)
    assert np.allclose(d.linear_to_srgb(d.srgb_to_linear(values)), values, atol=1e-9)


def test_underexposure_darkens_and_overexposure_brightens_and_clips(rgb_image: np.ndarray) -> None:
    base = gray(rgb_image).mean()
    means = [gray(d.underexpose(rgb_image, s)).mean() for s in (0.7, 1.5, 3.0)]
    assert base > means[0] > means[1] > means[2]
    bright = d.overexpose(rgb_image, 2.5)
    assert gray(bright).mean() > base
    assert (bright == 255).mean() > (rgb_image == 255).mean()


def test_gaussian_noise_has_requested_sigma_and_depends_on_seed() -> None:
    flat = np.full((200, 200, 3), 128, dtype=np.uint8)
    noisy = d.gaussian_noise(flat, 10.0, seed=1)
    residual = noisy.astype(np.float64) - 128.0
    assert residual.std() == pytest.approx(10.0, rel=0.03)
    assert abs(residual.mean()) < 0.2
    assert not np.array_equal(noisy, d.gaussian_noise(flat, 10.0, seed=2))


def test_salt_pepper_density(rgb_image: np.ndarray) -> None:
    out = d.salt_pepper_noise(rgb_image, 0.05, seed=4)
    changed = np.any(out != rgb_image, axis=2)
    assert changed.mean() == pytest.approx(0.05, abs=0.01)
    assert set(np.unique(out[changed])) <= {0, 255}


def test_lower_jpeg_quality_lowers_psnr(rgb_image: np.ndarray) -> None:
    scores = [psnr(rgb_image, d.jpeg_compression(rgb_image, q)) for q in (90, 40, 10, 3)]
    assert scores == sorted(scores, reverse=True)


def test_jpeg_truncation_damage_grows_as_less_data_is_kept(rgb_image: np.ndarray) -> None:
    damages = []
    for keep in (0.95, 0.7, 0.4):
        out, reference = d.jpeg_truncation(rgb_image, 92, keep)
        assert out.shape == rgb_image.shape
        damages.append(damaged_fraction(reference, out))
    assert damages == sorted(damages)
    assert damages[-1] > 0.3
    out, _ = d.jpeg_truncation(rgb_image, 92, 0.4)
    assert (out[-1] == 128).all()  # libjpeg fills missing blocks with mid-grey


def test_block_shuffle_moves_pixels_without_creating_new_ones(rgb_image: np.ndarray) -> None:
    out, reference = d.block_shuffle(rgb_image, 0.3, 16, seed=5)
    assert np.array_equal(reference, rgb_image)
    assert np.array_equal(np.sort(out.reshape(-1, 3), axis=0), np.sort(rgb_image.reshape(-1, 3), axis=0))
    assert 0.1 < damaged_fraction(reference, out) <= 0.35


@pytest.mark.parametrize("fill", ["black", "gray", "garbage"])
def test_band_loss_damages_about_target_area(rgb_image: np.ndarray, fill: str) -> None:
    out, reference = d.band_loss(rgb_image, 0.25, 1, fill, seed=6)
    assert damaged_fraction(reference, out) == pytest.approx(0.25, abs=0.08)


def test_band_loss_rejects_unknown_fill(rgb_image: np.ndarray) -> None:
    with pytest.raises(ValueError):
        d.band_loss(rgb_image, 0.2, 1, "smear", seed=1)


def test_channel_dropout_zeroes_one_channel_only(rgb_image: np.ndarray) -> None:
    out, _ = d.channel_dropout(rgb_image, 0.2, 2, seed=7)
    changed = np.any(out != rgb_image, axis=2)
    assert changed.mean() == pytest.approx(0.2, abs=0.08)
    assert (out[changed][:, 2] == 0).all()
    assert np.array_equal(out[:, :, :2], rgb_image[:, :, :2])


def test_hflip_is_an_involution(rgb_image: np.ndarray) -> None:
    assert np.array_equal(d.hflip(d.hflip(rgb_image)), rgb_image)
