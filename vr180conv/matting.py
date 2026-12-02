"""Foreground (subject) matting with BiRefNet."""

from __future__ import annotations

import threading

import cv2
import numpy as np

MODEL_REPO = "ZhengPeng7/BiRefNet"
MODEL_REVISION = "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"
MODEL_LICENSE = "MIT"
INPUT_SIZE = 1024

_model = None
_lock = threading.Lock()


def _load():
    global _model
    import torch
    from transformers import AutoModelForImageSegmentation

    with _lock:
        if _model is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = AutoModelForImageSegmentation.from_pretrained(
                MODEL_REPO, revision=MODEL_REVISION, trust_remote_code=True
            ).to(device).eval()
            if device == "cuda":
                model = model.half()
            _model = (model, device)
        return _model


def estimate_mask(image: np.ndarray) -> np.ndarray:
    """Return a float32 HxW alpha matte in [0, 1] (1 = subject)."""
    import torch

    model, device = _load()
    h, w = image.shape[:2]
    x = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = torch.from_numpy(x.transpose(2, 0, 1)[None]).to(device=device, dtype=next(model.parameters()).dtype)

    with torch.inference_mode():
        logits = model(x)[-1]
        mask = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
