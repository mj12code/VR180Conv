"""Colour helpers for the video path.

The still pipeline consumes full-range RGB. NVDEC is asked for that RGB, so the
only conversion on the way in is the one inside the decoder. Encoding passes the
same RGB to NVENC as ABGR (R, G, B, then opaque alpha). That pack does not
change the colour; NVENC does the single 4:2:0 conversion.
"""

from __future__ import annotations

import numpy as np

# Limited-range BT.709, the default for HD when the stream does not say.
_BT709_LIMITED = (1.5748, -0.187324, -0.468124, 1.8556)
_BT601_LIMITED = (1.402, -0.344136, -0.714136, 1.772)


def nv12_to_rgb(
    nv12: np.ndarray, height: int, width: int, *, limited: bool = True, matrix: str = "bt709",
) -> np.ndarray:
    """HWC uint8 RGB from a packed NV12 buffer of shape (height * 3 / 2, width)."""
    if nv12.shape[0] < height + height // 2 or nv12.shape[1] < width:
        raise ValueError(f"NV12 buffer {nv12.shape} is smaller than {width}x{height}")
    y = nv12[:height, :width].astype(np.float32)
    uv = nv12[height:height + height // 2, :width].astype(np.float32)
    cb = np.repeat(np.repeat(uv[:, 0::2], 2, axis=0), 2, axis=1)[:height, :width]
    cr = np.repeat(np.repeat(uv[:, 1::2], 2, axis=0), 2, axis=1)[:height, :width]
    kr, kg_u, kg_v, kb = _BT709_LIMITED if matrix != "bt601" else _BT601_LIMITED
    if limited:
        y = (y - 16.0) * (255.0 / 219.0)
        cb = cb - 128.0
        cr = cr - 128.0
    else:
        cb = cb - 128.0
        cr = cr - 128.0
    r = y + kr * cr
    g = y + kg_u * cb + kg_v * cr
    b = y + kb * cb
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def rgb_to_abgr(rgb: np.ndarray) -> np.ndarray:
    """Pack HWC RGB uint8 as ABGR. The memory order is R, G, B, A."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected HWC RGB, got {rgb.shape}")
    out = np.empty((rgb.shape[0], rgb.shape[1], 4), np.uint8)
    out[..., 0] = rgb[..., 0]
    out[..., 1] = rgb[..., 1]
    out[..., 2] = rgb[..., 2]
    out[..., 3] = 255
    return np.ascontiguousarray(out)
