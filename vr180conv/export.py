"""Compose and save side-by-side VR180 images and previews."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

VR180_SUFFIX = "_LR_180"


# Measured on a reference VR180 photo (1080 px per eye). Each eye has a
# black cap on its left and right edge, centred on the horizon. Side by side
# those caps are the left edge, the centre seam and the right edge.
_LENS_BULGE_DEG = 77 / 1080 * 180
_LENS_RADIUS_DEG = (_LENS_BULGE_DEG ** 2 + (278.5 / 1080 * 180) ** 2) / (2 * _LENS_BULGE_DEG)
_LENS_CENTER_DEG = 90.0 + (_LENS_RADIUS_DEG - _LENS_BULGE_DEG)


def _lens_caps(height: int, width: int) -> np.ndarray:
    """Float mask, 1 on the black lens caps of one eye, 0 on the picture."""
    lon = (np.arange(width) + 0.5) / width * 180.0 - 90.0
    lat = (0.5 - (np.arange(height) + 0.5) / height) * 180.0
    lon, lat = np.meshgrid(lon, lat)
    left = np.hypot(lon + _LENS_CENTER_DEG, lat)
    right = np.hypot(lon - _LENS_CENTER_DEG, lat)
    inside = _LENS_RADIUS_DEG - np.minimum(left, right)
    return np.clip(inside / 0.8, 0.0, 1.0).astype(np.float32)


def apply_lens_mask(eye: np.ndarray) -> np.ndarray:
    """Paint the reference image's black lens caps onto one eye."""
    cap = _lens_caps(eye.shape[0], eye.shape[1])[..., None]
    return np.clip(eye.astype(np.float32) * (1.0 - cap) + 0.5, 0, 255).astype(eye.dtype)


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.hstack([apply_lens_mask(left), apply_lens_mask(right)])


def anaglyph(
    left: np.ndarray,
    right: np.ndarray,
    max_width: int = 1440,
    background: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Red-cyan anaglyph (red from the left eye, green/blue from the right).

    With `background`, the empty rows above and below the subject are cut, so
    the preview panel is only as tall as the picture. The width stays the full
    view."""
    out = right.copy()
    out[..., 0] = left[..., 0]
    if background is not None:
        out = _trim_height(out, background)
    if out.shape[1] > max_width:
        h = round(out.shape[0] * max_width / out.shape[1])
        out = cv2.resize(out, (max_width, h), interpolation=cv2.INTER_AREA)
    return out


def _trim_height(image: np.ndarray, background: tuple[int, int, int], margin: float = 0.08) -> np.ndarray:
    """Drop the rows that are only `background`, keeping a small margin."""
    bg = np.asarray(background, np.int16)
    filled = np.abs(image.astype(np.int16) - bg).max(axis=2) > 12
    rows = np.nonzero(filled.any(axis=1))[0]
    if len(rows) == 0:
        return image
    y0, y1 = int(rows[0]), int(rows[-1])
    pad = max(2, int((y1 - y0) * margin))
    y0 = max(0, y0 - pad)
    y1 = min(image.shape[0], y1 + pad + 1)
    return image[y0:y1]


def depth_preview(depth: np.ndarray) -> np.ndarray:
    colored = cv2.applyColorMap((np.clip(depth, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def fit_in_frame(image: np.ndarray, frame: tuple[int, int], background: tuple[int, int, int]) -> np.ndarray:
    """Scale `image` to fit inside `frame` (height, width) without stretching.

    The result is exactly `frame`, centered on `background`, so it displays at
    the same size as another picture of that shape."""
    th, tw = frame
    canvas = np.empty((th, tw, 3), np.uint8)
    canvas[:] = background
    h, w = image.shape[:2]
    if h < 1 or w < 1 or th < 1 or tw < 1:
        return canvas
    scale = min(th / h, tw / w)
    nh = max(1, min(th, int(round(h * scale))))
    nw = max(1, min(tw, int(round(w * scale))))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (nw, nh), interpolation=interp)
    y0 = (th - nh) // 2
    x0 = (tw - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def output_path(input_path: str | Path, output_dir: str | Path) -> Path:
    return Path(output_dir) / f"{Path(input_path).stem}{VR180_SUFFIX}.jpg"


def save_jpeg(image: np.ndarray, path: str | Path, quality: int = 95) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path, "JPEG", quality=quality, subsampling=0)
    return path
