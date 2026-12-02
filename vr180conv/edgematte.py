"""How much of each pixel along a depth step belongs to the near part, and the
colour of the far part where it is hidden.

ViTMatte (Apache-2.0) gives the matte from a trimap: the near side sure, the
far side sure, and the band between unknown. LaMa (Apache-2.0, the TorchScript
`big-lama.pt`) continues the far colour under the near side from the far pixels
alone."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from . import MODELS_DIR

MATTE_REPO = "hustvl/vitmatte-small-composition-1k"
MATTE_REVISION = "6a58ad7646403c1df626fbd746900aec7361ea1d"
MATTE_LICENSE = "Apache-2.0"
INPAINT_PATH = MODELS_DIR / "big-lama.pt"
INPAINT_LICENSE = "Apache-2.0"
INPAINT_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
"""Where `tools.download_models` fetches the TorchScript LaMa (the one IOPaint uses)."""
INPAINT_MAX_SIDE = 1024
"""Longest side, in pixels, of a crop given to LaMa; a larger crop is reduced."""
INPAINT_PAD_PX = 64
"""Pixels of context kept around each filled region."""

_lock = threading.Lock()
_matte = None
_inpaint = None


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_matte():
    global _matte
    from transformers import VitMatteForImageMatting, VitMatteImageProcessor

    with _lock:
        if _matte is None:
            device = _device()
            model = VitMatteForImageMatting.from_pretrained(MATTE_REPO, revision=MATTE_REVISION).to(device).eval()
            processor = VitMatteImageProcessor.from_pretrained(MATTE_REPO, revision=MATTE_REVISION)
            _matte = (model, processor, device)
        return _matte


def _load_inpaint():
    global _inpaint
    import torch

    with _lock:
        if _inpaint is None:
            if not INPAINT_PATH.exists():
                raise FileNotFoundError(
                    f"{INPAINT_PATH} is missing: put the TorchScript LaMa model (big-lama.pt, Apache-2.0) there"
                )
            device = _device()
            _inpaint = (torch.jit.load(str(INPAINT_PATH), map_location=device).eval(), device)
        return _inpaint


def estimate_matte(rgb: np.ndarray, trimap: np.ndarray) -> np.ndarray:
    """Float32 HxW matte in [0, 1] of an RGB uint8 image from a trimap
    (uint8: 0 sure far, 255 sure near, anything between unknown)."""
    import torch
    from PIL import Image

    model, processor, device = _load_matte()
    inputs = processor(images=Image.fromarray(rgb), trimaps=Image.fromarray(trimap), return_tensors="pt")
    with torch.inference_mode():
        out = model(pixel_values=inputs["pixel_values"].to(device)).alphas
    h, w = rgb.shape[:2]
    return out[0, 0, :h, :w].float().clamp(0, 1).cpu().numpy()


def _crops(mask: np.ndarray, pad: int) -> list[tuple[int, int, int, int]]:
    """Boxes (y0, y1, x0, x1) around each group of nearby regions of `mask`."""
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    h, w = mask.shape
    boxes = []
    for i in range(1, count):
        x, y, bw, bh, _area = stats[i]
        boxes.append((max(y - pad, 0), min(y + bh + pad, h), max(x - pad, 0), min(x + bw + pad, w)))
    return boxes


def inpaint(rgb: np.ndarray, hole: np.ndarray, needed: np.ndarray | None = None) -> np.ndarray:
    """Uint8 RGB with the `needed` pixels (bool; default all of `hole`) filled in
    by LaMa. LaMa sees only the pixels outside `hole`; the rest of `hole` is
    filled in its crops but not returned, and pixels outside `needed` are
    returned as given."""
    model, device = _load_inpaint()
    import torch

    needed = hole if needed is None else needed & hole
    out = rgb.copy()
    for y0, y1, x0, x1 in _crops(needed, INPAINT_PAD_PX):
        crop = rgb[y0:y1, x0:x1]
        mask = hole[y0:y1, x0:x1]
        use = needed[y0:y1, x0:x1]
        if not use.any():
            continue
        h, w = mask.shape
        # What the hole held (the near surface) must not reach the pixels
        # around it: resizing or padding mixes neighbours, and the near
        # colour that leaked into the far pixels came out as a pale rim along
        # a cheek. So the hole is first given the colour of the nearest pixel
        # outside it, and the crop is padded, not resized, unless it is too big.
        known = ~mask
        if known.any():
            from scipy.ndimage import distance_transform_edt

            _, (iy, ix) = distance_transform_edt(mask, return_indices=True)
            crop = crop[iy, ix]
        scale = min(1.0, INPAINT_MAX_SIDE / max(h, w))
        if scale < 1.0:
            size = (max(8, int(round(w * scale / 8)) * 8), max(8, int(round(h * scale / 8)) * 8))
            small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            small_mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_AREA) > 0
            pad_h = pad_w = 0
        else:
            pad_h, pad_w = (-h) % 8, (-w) % 8
            small = cv2.copyMakeBorder(crop, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            small_mask = cv2.copyMakeBorder(mask.astype(np.uint8), 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT) > 0
        image = torch.from_numpy(small).to(device, torch.float32).permute(2, 0, 1)[None] / 255.0
        holes = torch.from_numpy(small_mask.astype(np.float32)).to(device)[None, None]
        with torch.inference_mode():
            result = model(image, holes)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        filled = (result * 255.0 + 0.5).astype(np.uint8)
        filled = filled[:h, :w] if scale >= 1.0 else cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
        out[y0:y1, x0:x1][use] = filled[use]
    return out
