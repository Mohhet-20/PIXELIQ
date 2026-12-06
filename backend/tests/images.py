"""Test images generated in code (deterministic). No binary fixtures are committed."""

from __future__ import annotations

import io
import struct
import zlib

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

U8 = NDArray[np.uint8]


def scene(height: int = 768, width: int = 1024, seed: int = 0) -> U8:
    """A photo-like RGB scene: smooth gradients, band-limited texture and solid shapes with sharp edges."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    image = np.zeros((height, width, 3), dtype=np.float64)
    image[..., 0] = 90 + 60 * np.sin(x / 97.0) + 40 * (y / height)
    image[..., 1] = 110 + 50 * np.cos(y / 63.0)
    image[..., 2] = 130 + 40 * np.sin((x + y) / 151.0)
    image += (cv2.GaussianBlur(rng.normal(0, 1, (height, width)), (0, 0), 2.0) * 25)[..., None]
    size = max(4, min(120, height // 4, width // 4))
    for _ in range(25):
        x0, y0 = int(rng.integers(0, width - size + 1)), int(rng.integers(0, height - size + 1))
        colour = tuple(float(v) for v in rng.integers(20, 235, 3))
        cv2.rectangle(image, (x0, y0), (x0 + int(rng.integers(size // 6 + 1, size + 1)),
                                        y0 + int(rng.integers(size // 6 + 1, size + 1))), colour, -1)
    return np.clip(image, 0, 255).astype(np.uint8)


def encode(array: U8, fmt: str = "PNG", **options: object) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, fmt, **options)
    return buffer.getvalue()


def png_with_declared_size(width: int, height: int) -> bytes:
    """A syntactically valid PNG header declaring a huge image (decompression-bomb probe); almost no data."""
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\0" * 64)) + \
        chunk(b"IEND", b"")
