"""Choose how one frame is placed: a face, a faceless blob, or an empty background.

A face keeps the still-photo placement. Anything else that forms a real foreground
blob is centred and sized from its own measured extent. A frame with almost no
foreground becomes a flat background, so a room or a stray mask cannot flicker
past the eyes.

A video is placed per shot, not per frame: one field of view, one metric scale
and one `ShotPlacement` for the whole shot, so MoGe's per-frame guesses do not
make the body breathe, and the subject's own motion stays in the picture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import render
from .scene import Subject

MIN_BLOB = 0.01
"""Largest connected foreground must cover at least this fraction of the frame."""
HOLD_FRAMES = 3
"""Empty or returning frames required before the video switches mode."""


@dataclass(frozen=True)
class Placement:
    """The view numbers `convert` needs, plus which rule produced them."""

    distance: float
    lat: float
    lon: float
    scale: float
    gain: float
    origin: float
    approach: float
    photo_near: float
    near: float
    kind: str


def largest_blob_mask(alpha: np.ndarray) -> np.ndarray:
    """Boolean mask of the largest connected piece of `alpha` above one half."""
    foreground = alpha > 0.5
    count, labels = cv2.connectedComponents(foreground.astype(np.uint8), connectivity=4)
    if count <= 1:
        return np.zeros(foreground.shape, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(sizes.argmax())


def blob_fraction(alpha: np.ndarray) -> float:
    """Share of the frame taken by the largest foreground blob."""
    return float(largest_blob_mask(alpha).mean())


def has_foreground(alpha: np.ndarray) -> bool:
    return blob_fraction(alpha) >= MIN_BLOB


def keep_largest_blob(alpha: np.ndarray) -> np.ndarray:
    """Drop every foreground except the largest blob, keeping its soft edge."""
    keep = cv2.dilate(largest_blob_mask(alpha).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return np.where(keep, alpha, 0).astype(np.float32)


def blank_sbs(eye: int, color: tuple[int, int, int]) -> np.ndarray:
    """A side-by-side frame filled with `color` and nothing from the photo."""
    image = np.empty((eye, eye * 2, 3), np.uint8)
    image[:] = color
    return image


def _centroid(subject: Subject) -> np.ndarray:
    shown = subject.texture[..., 3] > 127
    points = subject.points[shown]
    if len(points) == 0:
        h, w = shown.shape
        return subject.points[h // 2, w // 2].astype(np.float32)
    return np.median(points, axis=0).astype(np.float32)


def place_subject(
    subject: Subject, near_m: float = render.NEAR_BODY_M, aim_deg: float | None = None,
) -> Placement:
    """Frame `subject`. A detected face uses `frame_body` unchanged.

    Without a face the anchor becomes the blob's centroid and the vertical
    centre of the blob is the aim point. `subject.anchor` is replaced in that
    case. `aim_deg` is the throat latitude for a face and the blob-centre
    latitude otherwise."""
    from .measure import detect_face

    near_m = max(float(near_m), 1e-3)
    if detect_face(subject.texture[..., :3]) is not None:
        distance, lat, lon, scale, gain, origin, approach = render.frame_body(
            subject, near_m=near_m, throat_deg=aim_deg,
        )
        kind = "face"
    else:
        subject.anchor = _centroid(subject)
        distance, lat, lon, scale, gain, origin, approach = render.frame_blob(
            subject, near_m=near_m, center_deg=aim_deg,
        )
        kind = "blob"
    z_near = render._nearest_body_z(subject)
    return Placement(
        distance, lat, lon, scale, gain, origin, approach,
        0.0 if z_near is None else z_near, near_m, kind,
    )


CUT_RATIO = 4.0
"""A frame starts a new shot when it differs from the previous one this many
times more than neighbouring frames differ from theirs. Cuts in the samples
are 8-24 times; motion inside a shot stays under 3."""
CUT_MIN_CHANGE = 0.5
"""...and when that difference (mean absolute change of the normalised
64x64 grey frame) is at least this large, so a still shot's noise is not a cut."""
CUT_NEIGHBOURS = 8
"""Frames on each side whose differences set the usual change."""
MIN_NEAR_M = 0.30
"""No frame of a shot brings its nearest point closer than this, in metres."""
FOV_WINDOW_S = 2.0
"""Rolling median, in seconds, over the free field-of-view estimates of a shot.
Long enough to drop MoGe's frame-to-frame guess, short enough to follow a zoom."""
FOV_SMOOTH_S = 0.5
"""Smoothing, in seconds, applied after that median so a zoom has no steps."""
SCALE_DRIFT_S = 2.0
"""Smoothing, in seconds, of the chained scale disagreement. Slower drift is
left alone: it is where the frame-to-frame chain itself drifts."""
FLOW_WIDTH = 384
"""Frames are compared at this width when measuring the scale disagreement."""
MIN_FLOW_POINTS = 50
"""Body pixels that must be followed before a frame-to-frame step is trusted."""
GAIN_SMOOTH_S = 0.5
"""Smoothing, in seconds, over the per-frame life-size openings of a shot."""


@dataclass(frozen=True)
class ShotPlacement:
    """One placement for every frame of a shot.

    Each frame then sits where its own anchor lands under these numbers, so
    the subject's own motion (a step, a nod, a lean) is kept instead of being
    pulled back to one head position. `gain` is the shot's median opening,
    used for the eye-level latitude; each frame opens by `frame_gains`."""

    shift: float
    """Metres every point comes closer along its photo ray."""
    gain: float
    origin: float
    near: float
    kind: str


def frame_signature(image: np.ndarray) -> np.ndarray:
    """A small grey picture of the whole frame, with its brightness and contrast normalised.

    Cuts are found on the picture's structure rather than its colours: shots
    of one set (the same wall, the same outfit) share their colours, so a
    colour histogram barely changes at the cut between them."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (small - small.mean()) / (small.std() + 1e-6)


def cut_frames(signatures: list[np.ndarray]) -> set[int]:
    """Indices of frames that start a new shot.

    A cut changes the whole picture at once: that frame's difference from the
    previous one is far larger than the differences around it. Motion inside
    a shot (a walk, a pan) changes the picture a little on every frame."""
    if len(signatures) < 2:
        return set()
    change = np.array([
        float(np.mean(np.abs(signatures[i] - signatures[i - 1]))) for i in range(1, len(signatures))
    ])
    cuts = set()
    for k, value in enumerate(change):
        around = np.concatenate([change[max(0, k - CUT_NEIGHBOURS):k], change[k + 1:k + 1 + CUT_NEIGHBOURS]])
        usual = float(np.median(around)) if len(around) else 0.0
        if value >= CUT_MIN_CHANGE and value >= CUT_RATIO * max(usual, 1e-3):
            cuts.add(k + 1)
    return cuts


def shot_ids(
    signatures: list[np.ndarray], has_foreground: list[bool], hold: int = HOLD_FRAMES,
) -> list[int | None]:
    """Shot number of each foreground frame, None for a frame without one.

    A shot ends at a cut (`cut_frames`) or after `hold` empty frames in a
    row. One or two empty frames inside a shot do not split it: `FrameHold`
    repeats the picture across them, and the placement on either side must
    stay the same. A matte that grows or shrinks (a swinging leg or bag) is
    not a cut."""
    cuts = cut_frames(signatures)
    ids: list[int | None] = [None] * len(has_foreground)
    shot = -1
    fresh = True
    empty_run = 0
    for index, present in enumerate(has_foreground):
        if index in cuts:
            fresh = True
        if not present:
            empty_run += 1
            if empty_run >= hold:
                fresh = True
            continue
        if fresh:
            shot += 1
            fresh = False
        empty_run = 0
        ids[index] = shot
    return ids


def _smooth(values, valid, sigma: float) -> np.ndarray:
    """Gaussian average over the valid samples only; gaps take their neighbours' value."""
    from scipy.ndimage import gaussian_filter1d

    values = np.asarray(values, np.float64)
    valid = np.asarray(valid, bool) & np.isfinite(values)
    if not valid.any():
        return np.full(values.shape, np.nan)
    index = np.arange(len(values))
    if sigma <= 0.0 or len(values) == 1:
        filled = values.copy()
        filled[~valid] = np.interp(index[~valid], index[valid], values[valid])
        return filled
    num = gaussian_filter1d(np.where(valid, values, 0.0), sigma, mode="constant")
    den = gaussian_filter1d(valid.astype(np.float64), sigma, mode="constant")
    out = np.full(values.shape, np.nan)
    ok = den > 1e-6
    out[ok] = num[ok] / den[ok]
    if not ok.all():
        out[~ok] = np.interp(index[~ok], index[ok], out[ok])
    return out


def _end_value(values: np.ndarray, span: int) -> float:
    """The first value of `values` as a straight line through its first `span` samples sees it."""
    head = values[:span]
    if len(head) < 3:
        return float(values[0])
    slope, intercept = np.polyfit(np.arange(len(head)), head, 1)
    return float(intercept)


def _trend(values, sigma: float) -> np.ndarray:
    """Gaussian smoothing of a complete series that keeps its trend at the ends.

    The series is extended past each end by an odd reflection, which
    continues a steady trend instead of holding the end value, so a subject
    walking away at the start or end of a shot is not pulled toward the
    middle of the shot. The reflection pivots on a straight line fitted to
    the first (last) stretch, not on the end sample, so the end sample's own
    shake does not leak in. Inside, it is a plain Gaussian, which removes
    fast changes almost completely."""
    from scipy.ndimage import gaussian_filter1d

    values = np.asarray(values, np.float64)
    count = len(values)
    if sigma <= 0.0 or count < 3:
        return values.copy()
    pad = min(int(math.ceil(4.0 * sigma)), count - 1)
    span = max(3, int(round(2.0 * sigma)))
    first = _end_value(values, span)
    last = _end_value(values[::-1], span)
    left = 2.0 * first - values[pad:0:-1]
    right = 2.0 * last - values[-2:-pad - 2:-1]
    extended = np.concatenate([left, values, right])
    return gaussian_filter1d(extended, sigma, mode="nearest")[pad:pad + count]


def steady_fov(positions: list[int], fovs: list[float], count: int, fps: float) -> np.ndarray:
    """Horizontal field of view for each of `count` frames of one shot.

    `fovs` are MoGe's free estimates at frame `positions` (within the shot).
    Each frame takes the median of the estimates within `FOV_WINDOW_S` around
    it (only real estimates, so the shot's ends are not padded), which drops
    the frame-to-frame guess. A light Gaussian then lets a real zoom pass
    without steps."""
    pos = np.asarray(positions, np.float64)
    val = np.asarray(fovs, np.float64)
    half = max(FOV_WINDOW_S * fps / 2.0, 1.0)
    per_frame = np.empty(count, np.float64)
    for frame in range(count):
        near = np.abs(pos - frame) <= half
        per_frame[frame] = np.median(val[near]) if near.any() else val[np.argmin(np.abs(pos - frame))]
    return _trend(per_frame, FOV_SMOOTH_S * fps)


@dataclass
class FlowFrame:
    """One frame at `FLOW_WIDTH`: grey image, body mask and MoGe depth."""

    gray: np.ndarray
    body: np.ndarray
    depth: np.ndarray


def flow_frame(image: np.ndarray, alpha: np.ndarray, depth: np.ndarray) -> FlowFrame:
    h, w = image.shape[:2]
    width = min(FLOW_WIDTH, w)
    size = (width, max(1, round(h * width / w)))
    gray = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    body = cv2.resize(np.asarray(alpha, np.float32), size, interpolation=cv2.INTER_AREA) > 0.9
    body = cv2.erode(body.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return FlowFrame(gray, body, cv2.resize(np.asarray(depth, np.float32), size, interpolation=cv2.INTER_NEAREST))


def scale_step(before: FlowFrame, after: FlowFrame) -> float | None:
    """How far MoGe's depth scale moved from `before` to `after` (1 = not at all).

    A body that really comes closer gets smaller depths and a larger image
    by the same factor, so ``depth ratio * image scale`` stays 1. A change of
    MoGe's metric scale changes the depths alone. The body is followed with
    optical flow; the image scale and the depth ratio are taken on the part
    that moves as one piece (RANSAC), so a waving arm does not decide it.
    None when too little of the body could be followed."""
    if before.gray.shape != after.gray.shape:
        return None
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(before.gray, after.gray, None)
    ys, xs = np.nonzero(before.body)
    if len(ys) < MIN_FLOW_POINTS:
        return None
    if len(ys) > 4000:
        pick = np.linspace(0, len(ys) - 1, 4000).astype(int)
        ys, xs = ys[pick], xs[pick]
    tx = xs + flow[ys, xs, 0]
    ty = ys + flow[ys, xs, 1]
    h, w = after.gray.shape
    ix, iy = np.round(tx).astype(int), np.round(ty).astype(int)
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    ys, xs, tx, ty, ix, iy = ys[inside], xs[inside], tx[inside], ty[inside], ix[inside], iy[inside]
    kept = after.body[iy, ix]
    ys, xs, tx, ty, ix, iy = ys[kept], xs[kept], tx[kept], ty[kept], ix[kept], iy[kept]
    if len(ys) < MIN_FLOW_POINTS:
        return None
    src = np.column_stack([xs, ys]).astype(np.float32)
    dst = np.column_stack([tx, ty]).astype(np.float32)
    model, inlier = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if model is None or inlier is None or int(inlier.sum()) < MIN_FLOW_POINTS:
        return None
    use = inlier.reshape(-1).astype(bool)
    image_scale = float(np.hypot(model[0, 0], model[1, 0]))
    z0 = before.depth[ys[use], xs[use]]
    z1 = after.depth[iy[use], ix[use]]
    ok = (z0 > 1e-3) & (z1 > 1e-3)
    if int(ok.sum()) < MIN_FLOW_POINTS:
        return None
    return float(np.median(z1[ok] / z0[ok])) * image_scale


def scale_corrections(steps: list[float | None], fps: float) -> np.ndarray:
    """Per-frame factors that undo MoGe's metric-scale wobble in one shot.

    `steps[i]` is `scale_step` from frame i-1 to frame i (the first entry is
    ignored; None counts as no change). The steps are chained, and the chain's
    departure from its own slow trend is divided out. Real motion toward or
    away from the camera does not appear in the steps, so it is kept; nothing
    here assumes a face or a body keeps one size."""
    count = len(steps)
    if count == 0:
        return np.ones(0)
    log_step = np.array([0.0] + [0.0 if v is None or v <= 0 else math.log(v) for v in steps[1:]])
    chained = np.cumsum(log_step)
    return np.exp(_trend(chained, SCALE_DRIFT_S * fps) - chained)


def shot_placement(
    subjects: list[Subject], faces: list[bool], near_m: float = render.NEAR_BODY_M,
    aim_deg: float | None = None,
) -> ShotPlacement:
    """The shift, opening and eye-level latitude shared by one shot.

    The shift puts the shot's median nearest point at `near_m`, so a hand or
    bag that comes forward for a moment does not push the whole body back.
    No frame comes closer than `MIN_NEAR_M`. The opening is the median of the
    frames' life-size openings at that shift. A face shot puts its median
    throat at eye level (or at `aim_deg`); a faceless shot does the same with
    the blob's vertical middle."""
    near_m = max(float(near_m), 1e-3)
    kind = "face" if sum(bool(f) for f in faces) * 2 >= len(faces) else "blob"
    known = [z for z in (render._nearest_body_z(subject) for subject in subjects) if z is not None]
    if not known:
        return ShotPlacement(0.0, 1.0, 0.0, near_m, kind)
    shift = float(np.median(known)) - near_m
    floor = min(MIN_NEAR_M, near_m)
    if min(known) - shift < floor:
        shift = min(known) - floor
    gain = float(np.median([render._life_size_gain(s, shift + near_m, near_m) for s in subjects]))
    origin = 0.0
    if kind == "face":
        throats = [(s, render._throat_photo_lat(s)) for s, f in zip(subjects, faces) if f]
        throats = [(s, t) for s, t in throats if t is not None]
        if throats and aim_deg is None:
            origin = float(np.median([render._eye_level_origin(s, gain) for s, _t in throats]))
        elif throats:
            origin = float(np.median([t for _s, t in throats]) - float(aim_deg) / gain)
    else:
        centres = [c for c in (render._blob_center_photo_lat(s) for s in subjects) if c is not None]
        if centres:
            aim = 0.0 if aim_deg is None else float(aim_deg)
            origin = float(np.median(centres) - aim / gain)
    return ShotPlacement(float(shift), gain, origin, near_m, kind)


def frame_gains(subjects: list[Subject], shot: ShotPlacement, fps: float) -> np.ndarray:
    """The life-size opening of each frame at the shot's shift, lightly smoothed.

    Opening the angles matches life size at one depth only: a part at depth z
    is seen at gain * (z - shift) / z of its size. When the subject walks
    away from the camera inside a shot, one opening for the whole shot would
    make them grow. Each frame therefore opens for its own body; the steady
    metric scale keeps this from wobbling, and a short local fit removes what
    is left."""
    gains = np.array([
        render._life_size_gain(subject, shot.shift + shot.near, shot.near) for subject in subjects
    ], np.float64)
    log_gain = np.log(np.maximum(gains, 1e-3))
    return np.exp(_trend(log_gain, GAIN_SMOOTH_S * fps))


def pose_frame(
    subject: Subject, shot: ShotPlacement, lon_offset: float = 0.0, scale: float = 1.0,
    gain: float | None = None,
) -> Placement:
    """This frame's view under the shot's numbers.

    The head goes exactly where its own photo ray puts it after the shift and
    the opening, so `center_points` moves nothing: the frame keeps the
    subject's motion relative to the camera. `lon_offset` turns the shot
    sideways by the same angle in every frame. `gain` replaces the shot's
    opening for this frame (see `frame_gains`)."""
    opening = shot.gain if gain is None else float(gain)
    anchor_v = render._moved_anchor(subject.anchor, shot.shift)
    distance, lat, lon = render._posed_anchor(anchor_v, opening, shot.origin)
    return Placement(
        distance, lat, lon + float(lon_offset), float(scale), opening, shot.origin,
        shot.shift, shot.shift + shot.near, shot.near, shot.kind,
    )


def blob_anchor(subject: Subject) -> None:
    """Use the blob's centroid as the anchor, as `place_subject` does without a face."""
    subject.anchor = _centroid(subject)


class FrameHold:
    """Repeat the last picture across one or two empty frames.

    The clip starts on the background as soon as the frames are empty. After a
    subject has been shown, three empty frames in a row switch to the
    background, and three subject frames in a row switch back. The first
    subject of the clip is shown at once."""

    def __init__(self, frames: int = HOLD_FRAMES):
        self.frames = frames
        self.mode = "empty"
        self.seen_subject = False
        self.pending_subject = 0
        self.pending_empty = 0
        self.last: np.ndarray | None = None

    def step(self, has_subject: bool, picture: np.ndarray | None, blank: np.ndarray) -> np.ndarray:
        if self.mode == "empty":
            if not has_subject:
                self.pending_subject = 0
                return blank
            if not self.seen_subject:
                self.mode = "subject"
                self.seen_subject = True
                self.pending_empty = 0
                self.last = np.array(picture, copy=True)
                return self.last
            self.pending_subject += 1
            if self.pending_subject < self.frames:
                return blank
            self.mode = "subject"
            self.pending_subject = 0
            self.pending_empty = 0
            self.last = np.array(picture, copy=True)
            return self.last
        if has_subject:
            self.pending_empty = 0
            self.last = np.array(picture, copy=True)
            return self.last
        self.pending_empty += 1
        if self.pending_empty < self.frames:
            return self.last if self.last is not None else blank
        self.mode = "empty"
        self.pending_empty = 0
        self.pending_subject = 0
        self.last = None
        return blank
