"""Metric 3D geometry of a single photo with MoGe-3 (MIT).

MoGe-3 (a sparse 3D refiner on top of MoGe-2) needs `flex_gemm`, and `triton`
(`triton-windows` on Windows); `setup` installs them."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

MODEL_REPO = "Ruicheng/moge-3-vitl"
MODEL_REVISION = "184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be"
MODEL_LICENSE = "MIT"
SKY_DISTANCE = 300.0
"""Depth in metres given to pixels without geometry (sky, far away)."""

_model = None
_lock = threading.Lock()


@dataclass
class Geometry:
    points: np.ndarray
    """HxWx3 float32, metres, camera frame (x right, y down, z forward)."""
    fov: tuple[float, float]
    """Horizontal and vertical field of view of the photo in degrees."""


def device_name() -> str:
    import torch

    if torch.cuda.is_available():
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return "cpu"


def _load():
    global _model
    import torch
    from moge.model.v3 import MoGeModel

    with _lock:
        if _model is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _model = (MoGeModel.from_pretrained(MODEL_REPO, revision=MODEL_REVISION).to(device).eval(), device)
        return _model


def estimate_geometry(image: np.ndarray, fov_x: float | None = None) -> Geometry:
    """Metric point map and field of view for an RGB uint8 image.

    `fov_x` is the horizontal field of view in degrees when it is known. A
    video passes one value for a whole shot: MoGe otherwise estimates it per
    frame, and the metric scale wobbles with it."""
    import torch

    model, device = _load()
    x = torch.from_numpy(np.array(image, copy=True)).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.0
    with torch.inference_mode():
        out = model.infer(x, fov_x=None if fov_x is None else float(fov_x))
    points = out["points"].float().cpu().numpy()
    valid = out["mask"].cpu().numpy() & np.isfinite(points).all(-1) & (points[..., 2] > 1e-3)
    k = out["intrinsics"].float().cpu().numpy()

    # Pixels without geometry (sky) are put far away along their own ray.
    h, w = image.shape[:2]
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    rays = np.stack(np.broadcast_arrays((u[None] - k[0, 2]) / k[0, 0], (v[:, None] - k[1, 2]) / k[1, 1], 1.0), -1)
    points = np.where(valid[..., None], points, rays * SKY_DISTANCE)
    points = np.where(
        points[..., 2:3] > SKY_DISTANCE, points * (SKY_DISTANCE / np.maximum(points[..., 2:3], 1e-3)), points
    ).astype(np.float32)
    fov = (float(np.degrees(2 * np.arctan(0.5 / k[0, 0]))), float(np.degrees(2 * np.arctan(0.5 / k[1, 1]))))
    return Geometry(points=points, fov=fov)
