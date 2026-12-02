"""The subject of a photo as a metric 3D surface, cut out from its background."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from . import geometry

EYE_MOUTH_M = 0.066
"""Distance from the middle of the eyes to the middle of the mouth corners on an
adult (pupil to rima oris, mean 66 mm; doi:10.3390/prosthesis6050072)."""
EYE_DISTANCE_M = 0.063
"""Distance between the pupils of an adult (mean of about 63 mm, ANSUR)."""
SCALE_CHECK = (0.75, 1.33)
"""The eye distance should ask for a scale within these shares of the eye-mouth
one; outside them a landmark's depth is doubtful."""
_MIN_FACE_M = 1e-3

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceScale:
    factor: float
    """What the estimated points are multiplied by to give an adult's face size."""
    check: float | None
    """The factor the eye distance asks for, over `factor` (1 = they agree)."""

    @property
    def doubtful(self) -> bool:
        return self.check is not None and not SCALE_CHECK[0] <= self.check <= SCALE_CHECK[1]


@dataclass
class Subject:
    points: np.ndarray
    """HxWx3 float32, metres, the photo camera's frame (x right, y down, z forward)."""
    texture: np.ndarray
    """HxWx4 uint8 RGBA; alpha is the cut-out matte."""
    anchor: np.ndarray
    """Reference point: the middle of the subject's top part (its head)."""
    fov: tuple[float, float]
    face_scale: FaceScale | None = None
    """The correction `points` and `anchor` were multiplied by, if any."""


def face_scale(points: np.ndarray, image: np.ndarray, alpha: np.ndarray) -> FaceScale | None:
    """How much the estimated 3D must shrink or grow for the face to have an
    adult's size; None without a face whose landmarks lie on the subject.

    MoGe-2's metres run large on faces: on real stereo photos it put one face
    1.2 to 1.7 times too far and as much too big, and every size and depth step
    scales with it. The ruler is the distance from the eyes to the mouth. It
    runs along the face's own axis, so a turned head does not foreshorten it,
    and neither end sits on the outline, where a landmark of a turned head can
    take the depth of the hair behind. The distance between the eyes only
    checks it."""
    from .measure import detect_face

    face = detect_face(image[..., :3])
    if face is None or face.mouth_r is None or face.mouth_l is None:
        return None
    h, w = alpha.shape
    r = max(1, int(round(0.025 * face.w)))

    def at(point) -> np.ndarray | None:
        x = int(np.clip(round(point[0]), 0, w - 1))
        y = int(np.clip(round(point[1]), 0, h - 1))
        window = (slice(max(y - r, 0), y + r + 1), slice(max(x - r, 0), x + r + 1))
        on = alpha[window] > 0.5
        if not on.any():
            return None
        return np.median(points[window][on], axis=0).astype(np.float64)

    eye_r, eye_l, mouth_r, mouth_l = (at(p) for p in (face.eye_r, face.eye_l, face.mouth_r, face.mouth_l))
    both_eyes = eye_r is not None and eye_l is not None
    if both_eyes and mouth_r is not None and mouth_l is not None:
        lengths = [np.linalg.norm((eye_r + eye_l) / 2.0 - (mouth_r + mouth_l) / 2.0)]
    else:
        # In profile the far side's landmarks fall beside the head. An eye to
        # the mouth corner of its own side is the same length within 1%.
        lengths = [np.linalg.norm(e - m) for e, m in ((eye_r, mouth_r), (eye_l, mouth_l))
                   if e is not None and m is not None]
    if not lengths:
        return None
    eye_mouth = float(np.mean(lengths))
    if not eye_mouth > _MIN_FACE_M:
        return None
    factor = EYE_MOUTH_M / eye_mouth
    between = float(np.linalg.norm(eye_r - eye_l)) if both_eyes else 0.0
    check = (EYE_DISTANCE_M / between) / factor if between > _MIN_FACE_M else None
    return FaceScale(factor, check)


def _erode(mask: np.ndarray, px: int) -> np.ndarray:
    return cv2.erode(mask.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0


def _spread(values: np.ndarray, known: np.ndarray, sigma: float) -> np.ndarray:
    """Values of `known` pixels spread smoothly into the unknown ones
    (normalized convolution at growing scales)."""
    v = values.astype(np.float32)
    w = known.astype(np.float32)
    per_pixel = (lambda m: m[..., None]) if v.ndim == 3 else (lambda m: m)
    out = v * per_pixel(w)
    done = known.copy()
    s = sigma
    while not done.all() and s < 4 * max(v.shape[:2]):
        num = cv2.GaussianBlur(v * per_pixel(w), (0, 0), s)
        den = cv2.GaussianBlur(w, (0, 0), s)
        use = (den > 1e-3) & ~done
        out[use] = num[use] / per_pixel(den)[use]
        done |= use
        s *= 2
    return out


def anchor_point(points: np.ndarray, alpha: np.ndarray, top_fraction: float = 0.15) -> np.ndarray:
    ys, xs = np.nonzero(alpha > 0.5)
    if len(ys) < 100:
        h, w = alpha.shape
        return points[h // 2, w // 2].astype(np.float32)
    top, bottom = ys.min(), ys.max()
    sel = ys <= top + top_fraction * (bottom - top)
    return np.median(points[ys[sel], xs[sel]], axis=0).astype(np.float32)


def build_subject(
    image: np.ndarray, alpha: np.ndarray, geom: geometry.Geometry, life_size: bool = True,
) -> Subject:
    """With `life_size`, the 3D is scaled about the camera so a detected face has
    an adult's size (`face_scale`). The photo seen from the camera is unchanged.
    A video passes False and applies one factor to a whole shot."""
    a =np.clip(alpha, 0, 1).astype(np.float32)
    # The matte is soft inside the subject too (skin, cloth); only its outline
    # is meant to be translucent. Keep real background holes (e.g. between
    # stray hair and shoulder) transparent instead of closing them opaque.
    closed = cv2.morphologyEx((a > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)) > 0
    a = np.where(_erode(closed, 3) & (a > 0.25), 1.0, a).astype(np.float32)

    # The soft outline (hair, edges) takes a smooth continuation of the solid
    # part's depth, so it neither floats towards the background nor steps.
    z = geom.points[..., 2]
    core = _erode(a > 0.9, 2)
    if core.sum() < 50:
        core = a > 0.5
    z_sub = np.where(core, z, _spread(z, core, 2.0))
    rays = geom.points / np.maximum(geom.points[..., 2:3], 1e-6)
    points = (rays * z_sub[..., None]).astype(np.float32)
    scale = face_scale(points, image, a) if life_size else None
    if scale is not None:
        points = points * np.float32(scale.factor)
        if scale.doubtful:
            _log.warning(
                "face size: the eye distance asks for %.2f times the eye-mouth scale %.2f; check the result",
                scale.check, scale.factor,
            )

    # Colour without the background mixed in at the outline (I = aF + (1-a)B),
    # with the background B guessed from the pixels around the subject.
    h, w = a.shape
    small = (max(w // 4, 8), max(h // 4, 8))
    bg_small = _spread(cv2.resize(image, small, interpolation=cv2.INTER_AREA).astype(np.float32),
                       cv2.resize((a < 0.02).astype(np.uint8), small, interpolation=cv2.INTER_NEAREST) > 0, 1.0)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    f = (image.astype(np.float32) - (1 - a[..., None]) * bg) / np.maximum(a[..., None], 0.05)
    f = np.clip(f, image.astype(np.float32) - 30, image.astype(np.float32) + 30)
    edge = (a > 0.15) & (a < 0.98)
    rgb = np.where(edge[..., None], np.clip(f, 0, 255), image).astype(np.uint8)
    texture = np.dstack([rgb, (a * 255 + 0.5).astype(np.uint8)])
    return Subject(points, texture, anchor_point(points, a), geom.fov, scale)
