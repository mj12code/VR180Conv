"""Keep one subject's matte steady across a shot with SAM 2 (Apache-2.0).

BiRefNet cuts out each frame on its own: from one frame to the next it can
take in a cloth or a passer-by and drop it again, and the outline shimmers.
SAM 2 follows one object through the shot from a mask on its first frame. It
decides *which* pixels belong to the subject; BiRefNet still gives the soft
outline (hair) inside that region. Along the outline, what is left of the
shimmer is pulled toward the previous frame's matte carried along the
optical flow.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np

MODEL_REPO = "facebook/sam2.1-hiera-base-plus"
MODEL_REVISION = "b7320756a13354e7530a63935656d35b2f91a290"
MODEL_FILE = "sam2.1_hiera_base_plus.pt"
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
MODEL_LICENSE = "Apache-2.0"

KEEP_FRACTION = 0.0075
"""SAM 2's region is widened by this share of the frame's long side before it
gates BiRefNet's matte, so hair that SAM 2 cuts tight keeps its soft edge."""
SEED_SHARE = 0.15
"""Foreground pieces at least this share of the largest one seed the subject
(a hand or an arm the matte shows apart from the body)."""
LOST_SHARE = 0.2
"""When SAM 2's region covers less than this share of BiRefNet's largest
piece, the track is taken as lost and the frame keeps BiRefNet's matte."""
EDGE_AGREE = 0.2
"""Along the outline, a matte value this close to the previous frame's
(carried by the flow) is averaged with it; a bigger change is real motion."""
FLOW_WIDTH = 512

_predictor = None
_lock = threading.Lock()


def available() -> bool:
    """Whether the `sam2` package is installed."""
    try:
        import sam2  # noqa: F401
    except ImportError:
        return False
    return True


def _load():
    global _predictor
    import torch
    from huggingface_hub import hf_hub_download
    from sam2.build_sam import build_sam2_video_predictor

    with _lock:
        if _predictor is None:
            checkpoint = hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            # SAM 2's own post-processing, except the small-hole filling: that needs
            # its optional CUDA extension, which is not built here, and BiRefNet's
            # matte fills the subject inside the region anyway.
            overrides = [
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
                "++model.binarize_mask_from_pts_for_mem_enc=true",
                "++model.fill_hole_area=0",
            ]
            predictor = build_sam2_video_predictor(
                MODEL_CONFIG, checkpoint, device=device,
                apply_postprocessing=False, hydra_overrides_extra=overrides,
            )
            _predictor = (predictor, device)
        return _predictor


class FrameStore:
    """The analysed frames of a clip as JPEG files, for SAM 2's video loader."""

    def __init__(self):
        self._dir = Path(tempfile.mkdtemp(prefix="vr180conv_frames_"))
        self._frames: dict[int, Path] = {}

    def add(self, index: int, image: np.ndarray) -> None:
        path = self._dir / f"all_{index:06d}.jpg"
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        self._frames[index] = path

    def gray(self, index: int) -> np.ndarray:
        return cv2.imread(str(self._frames[index]), cv2.IMREAD_GRAYSCALE)

    def shot_folder(self, indices: list[int]) -> Path:
        """A folder holding just these frames, numbered from 0, as SAM 2 expects."""
        folder = Path(tempfile.mkdtemp(prefix="shot_", dir=self._dir))
        for order, index in enumerate(indices):
            target = folder / f"{order:06d}.jpg"
            try:
                os.link(self._frames[index], target)
            except OSError:
                shutil.copyfile(self._frames[index], target)
        return folder

    def close(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)


def seed_mask(alpha: np.ndarray) -> np.ndarray:
    """The subject's pieces on the first frame of a shot: the largest, and any big enough beside it."""
    foreground = (alpha > 0.5).astype(np.uint8)
    count, labels, stats, _centres = cv2.connectedComponentsWithStats(foreground, connectivity=4)
    if count <= 1:
        return foreground.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.nonzero(areas >= SEED_SHARE * areas.max())[0] + 1
    return np.isin(labels, keep)


def track_shot(folder: Path, count: int, first: np.ndarray) -> list[np.ndarray | None]:
    """SAM 2's mask of the seeded subject on each of the shot's `count` frames."""
    import torch

    predictor, device = _load()
    masks: list[np.ndarray | None] = [None] * count
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else _nullcontext()
    with torch.inference_mode(), autocast:
        state = predictor.init_state(str(folder), offload_video_to_cpu=True)
        predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=first)
        for frame_index, _ids, logits in predictor.propagate_in_video(state):
            masks[frame_index] = (logits[0, 0] > 0.0).float().cpu().numpy() > 0.5
        predictor.reset_state(state)
    return masks


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def gate(alpha: np.ndarray, region: np.ndarray | None) -> np.ndarray:
    """BiRefNet's matte inside SAM 2's (widened) region of the subject.

    Falls back to the matte's largest pieces when SAM 2 lost the subject."""
    if region is None:
        return alpha
    seed = seed_mask(alpha)
    if region.sum() < LOST_SHARE * max(int(seed.sum()), 1):
        return np.where(_widen(seed, alpha.shape), alpha, 0.0).astype(np.float32)
    return np.where(_widen(region, alpha.shape), alpha, 0.0).astype(np.float32)


def _widen(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    px = max(3, int(round(KEEP_FRACTION * max(shape))))
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))) > 0


def steady_edges(alpha: np.ndarray, previous: np.ndarray, gray: np.ndarray, previous_gray: np.ndarray) -> np.ndarray:
    """Pull the outline toward the previous frame's matte where they nearly agree.

    The previous matte is carried to this frame along the optical flow, so a
    moving subject is compared with itself. Only the soft outline is touched,
    and only where the two differ by less than `EDGE_AGREE`; larger changes
    are the subject really moving and are kept as they are."""
    h, w = alpha.shape
    width = min(FLOW_WIDTH, w)
    size = (width, max(1, round(h * width / w)))
    small_now = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    small_before = cv2.resize(previous_gray, size, interpolation=cv2.INTER_AREA)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(small_now, small_before, None)
    flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) * (w / width)
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    carried = cv2.remap(previous.astype(np.float32), grid_x + flow[..., 0], grid_y + flow[..., 1],
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    edge = (np.maximum(alpha, carried) > 0.02) & (np.minimum(alpha, carried) < 0.98)
    agree = edge & (np.abs(alpha - carried) < EDGE_AGREE)
    return np.where(agree, 0.5 * (alpha + carried), alpha).astype(np.float32)


def refine_shot(
    store: FrameStore, indices: list[int], mattes: dict[int, np.ndarray],
) -> dict[int, np.ndarray]:
    """Steady mattes (float 0..1) for one shot's frames.

    `mattes` holds BiRefNet's matte of each of `indices` (float 0..1)."""
    first = seed_mask(mattes[indices[0]])
    folder = store.shot_folder(indices)
    try:
        regions = track_shot(folder, len(indices), first)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    out: dict[int, np.ndarray] = {}
    previous = None
    previous_gray = None
    for index, region in zip(indices, regions):
        alpha = gate(mattes[index], region)
        gray = store.gray(index)
        if previous is not None and previous.shape == alpha.shape:
            alpha = steady_edges(alpha, previous, gray, previous_gray)
        out[index] = alpha
        previous, previous_gray = alpha, gray
    return out
