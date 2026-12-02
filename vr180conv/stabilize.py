"""Take the camera's shake out of a clip, keeping its intentional turns.

With the background cut away, nothing in the headset shows that the camera
moved: a shaking camera looks like a shaking person. The camera's turn from
one frame to the next is measured on the background, which the matte leaves
visible, and the subject is turned back by the part of that motion that is
too fast to be a pan.

Only rotation is removed. A camera that moves sideways or toward the subject
(a dolly) changes the parallax and is left as it is.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .scene import Subject

MODES = ("shake", "off", "full")
"""`shake` keeps pans and removes faster turns; `off` keeps the camera as shot;
`full` holds the first frame's view direction for the whole shot."""
TRACK_WIDTH = 640
"""Frames are tracked at this width."""
MIN_INLIERS = 30
"""Background points that must agree before a turn is trusted."""
SHAKE_SMOOTH_S = 0.3
"""Smoothing, in seconds, of the camera's direction. Slower turns are kept as pans."""
BACKGROUND_ALPHA = 0.05
"""Matte below this counts as background."""
INLIER_PX = 1.0
"""A background point agrees with a camera turn when it lands within this many
pixels (at tracking size) of where the turn puts it."""
RANSAC_ROUNDS = 200
"""Random two-point rotations tried before the best one is refined."""
GRID = 4
"""The frame is split into GRID x GRID regions to judge how widely a turn is backed."""


class Tracker:
    """Follows background corners from each frame to the next."""

    def __init__(self):
        self.prev_gray: np.ndarray | None = None
        self.prev_mask: np.ndarray | None = None

    def step(self, image: np.ndarray, alpha: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, tuple[int, int]] | None:
        """Matched background points (previous frame, this frame) at tracking size, and that size.

        None for the first frame or when too few corners were followed."""
        gray, mask = _prepared(image, alpha)
        prev_gray, prev_mask = self.prev_gray, self.prev_mask
        self.prev_gray, self.prev_mask = gray, mask
        if prev_gray is None or prev_gray.shape != gray.shape:
            return None
        corners = cv2.goodFeaturesToTrack(prev_gray, 400, 0.01, 8, mask=prev_mask)
        if corners is None or len(corners) < MIN_INLIERS:
            return None
        moved, status, _err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, corners, None, winSize=(21, 21), maxLevel=3)
        ok = status.reshape(-1) == 1
        prev_pts = corners.reshape(-1, 2)[ok]
        cur_pts = moved.reshape(-1, 2)[ok]
        h, w = gray.shape
        inside = (cur_pts[:, 0] >= 0) & (cur_pts[:, 0] < w) & (cur_pts[:, 1] >= 0) & (cur_pts[:, 1] < h)
        prev_pts, cur_pts = prev_pts[inside], cur_pts[inside]
        keep = mask[cur_pts[:, 1].astype(int), cur_pts[:, 0].astype(int)] > 0
        prev_pts, cur_pts = prev_pts[keep], cur_pts[keep]
        if len(prev_pts) < MIN_INLIERS:
            return None
        return prev_pts.astype(np.float32), cur_pts.astype(np.float32), (w, h)


def _prepared(image: np.ndarray, alpha: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Grey frame at tracking width and its background mask (away from the subject's edge)."""
    h, w = image.shape[:2]
    width = min(TRACK_WIDTH, w)
    height = max(1, round(h * width / w))
    gray = cv2.cvtColor(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    if alpha is None:
        return gray, np.full((height, width), 255, np.uint8)
    small = cv2.resize(np.asarray(alpha, np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    background = (small < BACKGROUND_ALPHA).astype(np.uint8) * 255
    margin = max(3, width // 100)
    background = cv2.erode(background, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    return gray, background


def _bearings(points: np.ndarray, size: tuple[int, int], fov_x: float) -> np.ndarray:
    w, h = size
    f = w / (2.0 * math.tan(math.radians(fov_x) / 2.0))
    rays = np.column_stack([(points[:, 0] - w / 2.0) / f, (points[:, 1] - h / 2.0) / f, np.ones(len(points))])
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def _fit_rotation(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Rotation R that best maps bearings `before` onto `after` (``after ~ R @ before``)."""
    u, _s, vt = np.linalg.svd(after.T @ before)
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, d]) @ vt


def _cells(points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Which `GRID` x `GRID` region of the frame each point lies in."""
    w, h = size
    col = np.clip((points[:, 0] / max(w, 1) * GRID).astype(int), 0, GRID - 1)
    row = np.clip((points[:, 1] / max(h, 1) * GRID).astype(int), 0, GRID - 1)
    return row * GRID + col


def _coverage(cells: np.ndarray, agree: np.ndarray) -> int:
    """Regions holding at least two points that agree."""
    counts = np.bincount(cells[agree], minlength=GRID * GRID)
    return int((counts >= 2).sum())


def rotation_between(
    prev_pts: np.ndarray, cur_pts: np.ndarray, size: tuple[int, int], fov_x: float,
    seed: int = 0,
) -> np.ndarray | None:
    """Camera-frame rotation R with ``bearing_now = R @ bearing_before`` for the background.

    A turning camera moves the whole background by one rotation, in every
    part of the frame. Hair, a cloth or a passer-by moves on its own and only
    in one part. So candidate rotations (pairs of points, and no turn at all)
    are scored by how many regions of the frame agree with them, not by how
    many points do: a swinging cloth with many corners must not outvote a
    still wall spread across the frame. The winner is refined on its points
    and must be backed by at least half of the regions that hold points."""
    count = len(prev_pts)
    if count < MIN_INLIERS:
        return None
    w, h = size
    f = w / (2.0 * math.tan(math.radians(fov_x) / 2.0))
    before = _bearings(prev_pts, size, fov_x)
    after = _bearings(cur_pts, size, fov_x)
    tolerance = INLIER_PX / f
    cells = _cells(prev_pts, size)
    occupied = _coverage(cells, np.ones(count, bool))

    def score(turn):
        agree = np.linalg.norm(after - before @ turn.T, axis=1) < tolerance
        return (_coverage(cells, agree), int(agree.sum())), agree

    best_score, best = score(np.eye(3))
    rng = np.random.default_rng(seed)
    for _ in range(RANSAC_ROUNDS):
        pick = rng.choice(count, 2, replace=False)
        candidate_score, agree = score(_fit_rotation(before[pick], after[pick]))
        if candidate_score > best_score:
            best_score, best = candidate_score, agree
    if int(best.sum()) < MIN_INLIERS or best_score[0] * 2 < occupied:
        return None
    turn = _fit_rotation(before[best], after[best])
    final_score, final = score(turn)
    if int(final.sum()) < MIN_INLIERS or final_score[0] * 2 < occupied:
        return None
    return _fit_rotation(before[final], after[final])


def corrections(rotations: list[np.ndarray | None], fps: float, mode: str = "shake") -> list[np.ndarray]:
    """One rotation per frame of a shot that turns its subject into the steadied view.

    `rotations[i]` is the camera's turn from frame i-1 to frame i (the first
    entry is ignored; None holds the direction). The camera's direction is
    chained over the shot. `shake` follows a local quadratic fit of it, so
    pans and slow tilts stay and anything faster is undone. `full` keeps the
    first frame's direction. `off` changes nothing."""
    from scipy.spatial.transform import Rotation

    from .framing import _trend

    count = len(rotations)
    if mode == "off" or count == 0:
        return [np.eye(3) for _ in range(count)]
    if mode not in MODES:
        raise ValueError(f"stabilize must be one of {MODES}: {mode}")
    world = [np.eye(3)]
    for turn in rotations[1:]:
        world.append((np.eye(3) if turn is None else turn) @ world[-1])
    if mode == "full":
        return [w.T for w in world]
    vectors = Rotation.from_matrix(np.stack(world)).as_rotvec()
    steady = np.column_stack([_trend(vectors[:, axis], SHAKE_SMOOTH_S * fps) for axis in range(3)])
    target = Rotation.from_rotvec(steady).as_matrix()
    return [t @ w.T for t, w in zip(target, world)]


def turn_subject(subject: Subject, rotation: np.ndarray) -> None:
    """Turn the subject's points (camera frame) and anchor by `rotation`, in place."""
    r = np.asarray(rotation, np.float64)
    shape = subject.points.shape
    subject.points = (subject.points.reshape(-1, 3).astype(np.float64) @ r.T).reshape(shape).astype(np.float32)
    subject.anchor = (r @ subject.anchor.astype(np.float64)).astype(np.float32)


def angle_deg(rotation: np.ndarray) -> float:
    """Size of a rotation, in degrees."""
    cos = (float(np.trace(rotation)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))
