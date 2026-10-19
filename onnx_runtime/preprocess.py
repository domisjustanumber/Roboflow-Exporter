"""Host preprocessing for ONNX RF-DETR artifacts.

The ONNX graph consumes ImageNet-normalized float32 RGB NCHW. Preprocessing is host-side and
identical for the Python and ONNX accuracy passes: ``to_tensor -> bilinear resize(antialias=False)
-> ImageNet normalize``. This implementation is NumPy-only so the ONNX package does not depend on
PyTorch.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image as PILImage

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _bilinear_resize_half_pixel(
    source: NDArray[np.float32],
    out_h: int,
    out_w: int,
) -> NDArray[np.float32]:
    """Resize ``(K, H, W)`` with half-pixel centers and no antialias filter.

    Matches ``torchvision.transforms.functional.resize(..., antialias=False)`` and
    ``interpolate(mode="bilinear", align_corners=False)``.
    """
    src_h, src_w = source.shape[-2], source.shape[-1]
    src_y = (np.arange(out_h, dtype=np.float32) + 0.5) * (src_h / out_h) - 0.5
    src_x = (np.arange(out_w, dtype=np.float32) + 0.5) * (src_w / out_w) - 0.5
    src_y = np.clip(src_y, 0.0, src_h - 1)
    src_x = np.clip(src_x, 0.0, src_w - 1)
    y0 = np.floor(src_y).astype(np.int64)
    x0 = np.floor(src_x).astype(np.int64)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    dy = (src_y - y0)[:, None]
    dx = (src_x - x0)[None, :]

    if 3 * src_h < 4 * out_h:
        left = np.take(source, x0, axis=-1)
        right = np.take(source, x1, axis=-1)
        horizontal = (1 - dx) * left + dx * right
        output = (1 - dy) * horizontal[..., y0, :] + dy * horizontal[..., y1, :]
    else:
        a = source[..., y0[:, None], x0[None, :]]
        b = source[..., y0[:, None], x1[None, :]]
        c = source[..., y1[:, None], x0[None, :]]
        d = source[..., y1[:, None], x1[None, :]]
        output = (1 - dy) * ((1 - dx) * a + dx * b) + dy * ((1 - dx) * c + dx * d)
    return np.asarray(output, dtype=np.float32)


def load_image(path: str | Path) -> PILImage.Image:
    """Load an image fully and convert it to RGB."""
    with PILImage.open(path) as handle:
        handle.load()
        return handle.convert("RGB")


def preprocess_to_nchw(
    image: PILImage.Image,
    height: int,
    width: int,
    channels: int = 3,
) -> NDArray[np.float32]:
    """Resize and ImageNet-normalize one image to ``(1, C, H, W)`` float32 NCHW."""
    if height < 1 or width < 1:
        raise ValueError("height and width must be positive")
    pil_mode = "L" if channels == 1 else "RGB"
    array = np.asarray(image.convert(pil_mode), dtype=np.float32) / 255.0
    if array.ndim == 2:
        array = array[:, :, np.newaxis]
    chw = _bilinear_resize_half_pixel(array.transpose(2, 0, 1), height, width)
    mean = np.array([IMAGENET_MEAN[index % 3] for index in range(channels)], dtype=np.float32)[
        :, np.newaxis, np.newaxis
    ]
    std = np.array([IMAGENET_STD[index % 3] for index in range(channels)], dtype=np.float32)[
        :, np.newaxis, np.newaxis
    ]
    normalized = (chw - mean) / std
    return np.expand_dims(normalized, axis=0).astype(np.float32, copy=False)


def preprocess_batch(
    images: Iterable[PILImage.Image],
    height: int,
    width: int,
    channels: int = 3,
) -> NDArray[np.float32]:
    """Stack images into one ``(N, C, H, W)`` float32 array."""
    arrays = [preprocess_to_nchw(image, height, width, channels) for image in images]
    if not arrays:
        raise ValueError("cannot build an empty batch")
    return np.concatenate(arrays, axis=0)


def load_and_preprocess(path: str | Path, height: int, width: int, channels: int = 3) -> NDArray[np.float32]:
    """Load one image and preprocess it."""
    return preprocess_to_nchw(load_image(path), height, width, channels)


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "load_and_preprocess",
    "load_image",
    "preprocess_batch",
    "preprocess_to_nchw",
]
