"""Split a photo's depth steps into a near and a far surface, once, in photo pixels.

Where a near part of the subject ends in front of a far one (a cheek in front
of hair, a chin in front of a neck, a shoulder in front of hair), one surface
cannot be drawn from two eyes without stretching the near part across the
gap, or inventing the gap's colour for each eye alone. So there are two
continuous surfaces. The far one is continued under the near edge, with depth
and colour taken from far pixels only; the near one is continued past its own
edge, and a matte says how much of each pixel there is the near part. Both
eyes draw the same two layers.

Where the step lies is read from the depth: MoGe-2 puts it within a pixel or
two of the photo's own edge (median 0-1 px on every marked area of
tools/vr180_rois.json). The photo is not asked where the edge is. The depth is
only soft: the step spreads over 4-7 px, and a pixel in that ramp has the depth
of neither surface, so the ramp's pixels are given to one side and take that
side's depth.

Nothing here depends on the view or on a face."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

CLIFF_SLOPE = 4.0
"""A depth change steeper than this many pixel widths per pixel is a step, not
a surface (the same rule as `render.STEP_SLOPE`, here over a window)."""
CLIFF_MIN_M = 0.02
"""Smallest step that matters: one output pixel of eye parallax (2160 px over
180 degrees, 31.5 mm from the middle) at the nearest placement, 0.6 m."""
WINDOW_PX = 4
"""Radius of the window over which a step is read. MoGe's ramp is 3-7 px."""
SLOPE_PERCENTILE = 25
"""The surface's own slope in a window is this percentile of the depth change
between neighbouring pixels: a step's ramp covers a minority of the window, a
receding surface (a hat brim seen edge on) all of it."""
BAND_PX = 3
"""Within this many pixels of a step, depth and colour are mixed: the ramp is
4-7 px wide. A far strip narrower than twice this has no pixel of its own."""
FLYING_SHARE = 0.25
"""A pixel whose depth is within this share of a step's height of one surface's
depth is that surface's; one in the middle has the depth of neither."""
MIXED_MATTE = 0.05
"""A far pixel with more of the near surface than this in it has its colour mixed."""
REACH_PX = 40
"""Pixels from a step over which pixels are told apart as near or far."""
BORDER_FEATHER = 0.02
"""Share of the photo over which the render fades its border (`render_eye`'s feather)."""
BORDER_MARGIN_PX = 4
OPAQUE = 204
"""Matte value from which a pixel is solid."""
FEATURE_EYE_ALONG = 0.32
"""Half-length of the protected eye region along the eye line, in eye spacings."""
FEATURE_EYE_ACROSS = 0.2
"""Half-height of the protected eye region, in eye spacings."""
FEATURE_MOUTH = 0.08
"""Margin around the mouth corners, in eye spacings."""
FEATURE_LIP = 0.2
"""How far below the mouth corners the lower lip reaches, in eye spacings."""
FEATURE_BEHIND_M = 0.04
"""Inner-face pixels lie at most this far behind the eyes; farther is hair behind the face."""
FEATURE_PX = 2
"""Margin kept off the protected features."""


@dataclass(frozen=True)
class Cliffs:
    core: np.ndarray
    """Bool: pixels whose window holds a step."""
    near: np.ndarray
    """Bool: solid pixels within `REACH_PX` of a step that are on its near side."""
    far: np.ndarray
    """Bool: the same, on its far side."""
    band: np.ndarray
    """Bool: solid pixels within `BAND_PX` of a step, whose own depth and colour are mixed."""
    z_near: np.ndarray
    """Float32 depth of the near surface, continued past its edge over the band and the far side."""
    z_far: np.ndarray
    """Float32 depth of the far surface, continued under the near side and the band."""
    distance: np.ndarray
    """Float32 pixels to the nearest step."""
    reach: int

    @property
    def empty(self) -> bool:
        return not bool(self.core.any())


def focal_px(width: int, fov_x_deg: float) -> float:
    return width / (2.0 * math.tan(math.radians(fov_x_deg) / 2.0))


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _extremes(z: np.ndarray, valid: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Nearest and farthest valid depth within radius `r` (1e6 and -1 where none)."""
    k = _disk(r)
    hi = cv2.dilate(np.where(valid, z, -1.0).astype(np.float32), k)
    lo = cv2.erode(np.where(valid, z, 1e6).astype(np.float32), k)
    return lo, hi


def extend(values: np.ndarray, known: np.ndarray, region: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """`values` of the `known` pixels continued smoothly into `region` (normalized
    convolution at growing scales, smallest first). Known pixels keep their value;
    pixels no scale reaches keep theirs too."""
    v = values.astype(np.float32)
    per = (lambda m: m[..., None]) if v.ndim == 3 else (lambda m: m)
    w = known.astype(np.float32)
    out = v.copy()
    todo = region & ~known
    num_src = v * per(w)
    s = sigma
    limit = 4 * max(v.shape[:2])
    while todo.any() and s < limit:
        num = cv2.GaussianBlur(num_src, (0, 0), s)
        den = cv2.GaussianBlur(w, (0, 0), s)
        use = todo & (den > 1e-3)
        out[use] = num[use] / per(den)[use]
        todo &= ~use
        s *= 2.0
    return out


def _with_sure_pixels(side: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """The connected pieces of `side` that hold at least one pixel of `sure`."""
    count, labels = cv2.connectedComponents(side.astype(np.uint8), connectivity=8)
    if count <= 1:
        return side
    has = np.zeros(count, bool)
    has[np.unique(labels[sure])] = True
    has[0] = False
    return has[labels]


def feature_mask(rgb: np.ndarray, z: np.ndarray) -> np.ndarray | None:
    """Bool mask of the face's features (eyes, nose, lips), or None without a face.

    The region is the convex hull of the eyes, the nose tip and the mouth
    corners (YuNet landmarks). Layered there, the far eye lies behind the
    nose's side, and the part of it the nose hides in the photo is not in the
    photo: the layers invented it, and a whited-out eye, or an eye sunk deep
    into the face, was seen. The cheeks, the jaw and the chin are outside the
    hull; there the face ends in front of hair, a neck or a hand.

    The hull keeps only pixels on the face's own surface: in profile the far
    eye's corner reaches past the face onto the hair behind it, and that edge
    is a step."""
    from .measure import detect_face

    face = detect_face(rgb)
    if face is None or face.nose is None or face.mouth_r is None or face.mouth_l is None:
        return None
    er, el = np.asarray(face.eye_r, np.float64), np.asarray(face.eye_l, np.float64)
    axis = el - er
    iod = float(np.hypot(*axis))
    if iod < 2.0:
        return None
    along = axis / iod
    across = np.array([-along[1], along[0]])
    pts = []
    for eye in (er, el):
        for sa, sc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            pts.append(eye + iod * (sa * FEATURE_EYE_ALONG * along + sc * FEATURE_EYE_ACROSS * across))
    nose = np.asarray(face.nose, np.float64)
    pts.append(nose)
    for corner in (face.mouth_r, face.mouth_l):
        c = np.asarray(corner, np.float64)
        pts += [c + FEATURE_MOUTH * iod * d for d in (along, -along, -across)]
        pts.append(c + FEATURE_LIP * iod * across)
    h, w = z.shape
    hull = cv2.convexHull(np.round(np.array(pts)).astype(np.int32))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    mask = mask > 0
    if mask.any():
        at = [z[int(np.clip(round(p[1]), 0, h - 1)), int(np.clip(round(p[0]), 0, w - 1))] for p in (er, el, nose)]
        mask &= z <= float(np.max(at)) + FEATURE_BEHIND_M
    return mask if mask.any() else None


def find_cliffs(
    z: np.ndarray, solid: np.ndarray, f_px: float, reach: int = REACH_PX, protect: np.ndarray | None = None,
) -> Cliffs:
    """Find the depth steps of a subject and the two surfaces on either side.

    `z` is the depth in metres, `solid` marks the pixels with a matte of at
    least `OPAQUE`, `f_px` the photo's focal length in pixels. No step is
    found within `protect` (see `feature_mask`)."""
    h, w = z.shape
    z = z.astype(np.float32)
    none = np.zeros((h, w), bool)
    empty = Cliffs(none, none, none, none, z, z, np.full((h, w), np.inf, np.float32), reach)
    if int(solid.sum()) < 100:
        return empty
    lo, hi = _extremes(z, solid, WINDOW_PX)
    found = (hi > 0.0) & (lo < 1e5)
    limit = np.maximum(CLIFF_MIN_M, CLIFF_SLOPE * (2 * WINDOW_PX) * np.where(found, lo, 0.0) / f_px)
    # A surface that recedes steeply (a brim seen edge on) changes depth across
    # a window as much as a step does, without a step: its own slope is taken out.
    from scipy.ndimage import percentile_filter

    change = np.zeros((h, w), np.float32)
    dx = np.abs(np.diff(z, axis=1)) * (solid[:, 1:] & solid[:, :-1])
    dy = np.abs(np.diff(z, axis=0)) * (solid[1:] & solid[:-1])
    change[:, 1:] = dx
    change[1:] = np.maximum(change[1:], dy)
    slope = percentile_filter(change, SLOPE_PERCENTILE, size=2 * WINDOW_PX + 1) * (2 * WINDOW_PX)
    core = solid & found & ((hi - lo - slope) > limit)
    # The render fades the photo's own border out; a step the frame cuts
    # through has no far side in the photo.
    by = int(math.ceil(BORDER_FEATHER * h)) + BORDER_MARGIN_PX
    bx = int(math.ceil(BORDER_FEATHER * w)) + BORDER_MARGIN_PX
    inner = np.zeros((h, w), bool)
    inner[by:h - by, bx:w - bx] = True
    core &= inner
    if protect is not None:
        core &= ~(cv2.dilate(protect.astype(np.uint8), _disk(FEATURE_PX)) > 0)
    if not core.any():
        return empty

    from scipy.ndimage import distance_transform_edt

    distance, (iy, ix) = distance_transform_edt(~core, return_indices=True)
    distance = distance.astype(np.float32)
    # Right at a step each pixel is told apart from the middle of the nearest
    # step. Farther out, a smooth slope may cross that middle without any step
    # there, so a pixel takes the side of the nearest pixel that was told apart.
    mid = (0.5 * (lo + hi))[iy, ix]
    zone = solid & (distance <= 2 * BAND_PX)
    seed_near, seed_far = zone & (z < mid), zone & (z >= mid)
    if not seed_near.any() or not seed_far.any():
        return empty
    _, (jy, jx) = distance_transform_edt(~(seed_near | seed_far), return_indices=True)
    region = solid & (distance <= reach)
    near = region & seed_near[jy, jx]
    far = region & ~seed_near[jy, jx]
    # The band: within a few pixels of where the two sides meet, depth and colour are mixed.
    meeting = (near & (cv2.dilate(far.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)) | (
        far & (cv2.dilate(near.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
    band = region & (cv2.dilate(meeting.astype(np.uint8), _disk(BAND_PX - 1)) > 0)
    # A pixel in the middle of the step's height has the depth of neither side.
    height = (hi - lo)[iy, ix]
    flying = region & (z > lo[iy, ix] + FLYING_SHARE * height) & (z < hi[iy, ix] - FLYING_SHARE * height)
    # A side with no pixel of its own cannot give a depth or a colour: it is
    # left as the photo has it.
    near = _with_sure_pixels(near, near & ~flying)
    far = _with_sure_pixels(far, far & ~flying)
    sure_near = near & ~flying
    sure_far = far & ~flying
    if not sure_near.any() or not sure_far.any():
        return empty
    band &= near | far
    spread = region | (cv2.dilate(region.astype(np.uint8), _disk(BAND_PX)) > 0)
    z_near = np.where(sure_near, z, extend(z, sure_near, spread))
    z_far = np.where(sure_far, z, extend(z, sure_far, spread))
    return Cliffs(core, near, far, band, z_near.astype(np.float32), z_far.astype(np.float32), distance, reach)


CONTEXT_PX = 24
"""The far surface is continued under the near side this far past the part that is shown at most."""


TRUST_LAB = (6.0, 18.0)
"""Colour distance (CIE Lab) between the near and the far colour of an edge, below
which the matte model is not trusted (dark lace on dark lace: it called some of
the lace see-through, and the far colour showed as black specks) and above which
it decides fully."""


def near_matte(rgb: np.ndarray, solid: np.ndarray, cliffs: Cliffs) -> np.ndarray:
    """Float32 matte of the near surface: 1 inside it, 0 on the far side, and
    ViTMatte's estimate across the band between them where the two sides differ
    in colour. Where they do not, a matte cannot tell them apart, and the depth's
    own side is used."""
    from .edgematte import estimate_matte

    trimap = np.where(solid, 255, 0).astype(np.uint8)
    trimap[cliffs.far & ~cliffs.band] = 0
    trimap[cliffs.band] = 128
    matte = estimate_matte(rgb, trimap)
    hard = np.where(cliffs.near, 1.0, 0.0).astype(np.float32)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    sure_near, sure_far = cliffs.near & ~cliffs.band, cliffs.far & ~cliffs.band
    if sure_near.any() and sure_far.any():
        contrast = np.linalg.norm(extend(lab, sure_near, cliffs.band, 2.0) - extend(lab, sure_far, cliffs.band, 2.0), axis=-1)
        trust = np.clip((contrast - TRUST_LAB[0]) / (TRUST_LAB[1] - TRUST_LAB[0]), 0.0, 1.0)
    else:
        trust = np.zeros(matte.shape, np.float32)
    band_alpha = trust * matte + (1.0 - trust) * hard
    return np.where(cliffs.band, band_alpha, np.where(cliffs.far, 0.0, 1.0)).astype(np.float32)


def _shown(cliffs: Cliffs, reach: int) -> np.ndarray:
    return cliffs.band | (cliffs.near & (cliffs.distance <= reach))


def far_colour(rgb: np.ndarray, solid: np.ndarray, cliffs: Cliffs, reach: int, alpha: np.ndarray):
    """The far surface's colour where the near part hides it, from far pixels only.

    Returns `(colour, shown)`: `colour` is uint8 RGB, and `shown` the pixels
    within `reach` of a step on the near side, and the band, where it is meant
    to be used. A far pixel with none of the near surface in it keeps its colour."""
    from .edgematte import inpaint

    # LaMa sees the far pixels and nothing else: no near colour, and no
    # unrelated part of the photo, can be continued into the far surface.
    shown = _shown(cliffs, reach)
    known = cliffs.far & ~cliffs.band | (cliffs.far & (alpha < MIXED_MATTE))
    return inpaint(rgb, ~known, shown), shown


UNMIX_CLAMP = 25.0
"""The near colour taken out of a mixed edge pixel stays this close to the photo."""
SOLID_MATTE = 0.25
"""Below this matte a pixel holds too little of the near colour to read it."""


def hard_matte(rgb: np.ndarray, solid: np.ndarray, cliffs: Cliffs) -> np.ndarray:
    """The matte without a model: 1 on the near side of each step, 0 on the far side."""
    return np.where(cliffs.near | ~cliffs.far, 1.0, 0.0).astype(np.float32)


def extended_far_colour(rgb: np.ndarray, solid: np.ndarray, cliffs: Cliffs, reach: int, alpha: np.ndarray):
    """`far_colour` without a model: the far pixels' colour spread smoothly under the near side."""
    shown = _shown(cliffs, reach)
    known = cliffs.far & ~(cliffs.band & (alpha >= MIXED_MATTE))
    return np.clip(extend(rgb.astype(np.float32), known, shown, 2.0) + 0.5, 0, 255).astype(np.uint8), shown


@dataclass
class Split:
    """Everything about a subject's near and far surfaces that does not depend on the view."""

    cliffs: Cliffs
    rgb: np.ndarray
    """Uint8 photo colour."""
    solid: np.ndarray
    alpha: np.ndarray
    """Float32 matte of the near surface (see `near_matte`)."""
    colour: object = far_colour
    """`far_colour`-like: `colour(rgb, solid, cliffs, reach, alpha)`."""
    _far: dict = None

    def far_rgb(self, reach: int) -> np.ndarray:
        """Uint8 far colour for pixels within `reach` of a step (cached by reach, rounded up to 4)."""
        reach = int(4 * math.ceil(max(reach, 1) / 4))
        if self._far is None:
            self._far = {}
        if reach not in self._far:
            colour, shown = self.colour(self.rgb, self.solid, self.cliffs, reach, self.alpha)
            self._far[reach] = np.where(shown[..., None], colour, self.rgb)
        return self._far[reach]

    def near_colour(self, far: np.ndarray) -> np.ndarray:
        """Float32 colour of the near surface in the band, without the far colour in it.

        A pixel on the band holds some of each surface. Its near colour is the
        photo's where the matte is full, and the colour continued from the near
        side's own pixels where it is not: taking the far colour out of the
        pixel (I = aF + (1-a)B) printed grey strokes wherever the far colour
        and the matte were a little off."""
        c = self.cliffs
        image = self.rgb.astype(np.float32)
        known = c.near & ~c.band
        if not known.any():
            return image
        inward = extend(image, known, c.band | c.far | c.near, 1.0)
        a = self.alpha[..., None]
        return np.where(c.band[..., None], a * image + (1.0 - a) * inward, image)


_SPLITS: dict = {}


def split_subject(texture: np.ndarray, points: np.ndarray, fov_x_deg: float, matte=None, colour=None) -> Split | None:
    """The subject's near/far split (cached per subject: it does not depend on the view).

    `points` is the subject's HxWx3 point map. `matte` and `colour` replace
    `near_matte` and `far_colour`; None without a step."""
    key = (id(points), id(texture), id(matte), id(colour))
    hit = _SPLITS.get(key)
    if hit is not None and hit[0] is points and hit[1] is texture:
        return hit[2]
    z = points[..., 2]
    solid = texture[..., 3] >= OPAQUE
    cliffs = find_cliffs(z, solid, focal_px(texture.shape[1], fov_x_deg), protect=feature_mask(texture[..., :3], z))
    split = None
    if not cliffs.empty:
        rgb = np.ascontiguousarray(texture[..., :3])
        split = Split(cliffs, rgb, solid, (matte or near_matte)(rgb, solid, cliffs), colour or far_colour)
    _SPLITS[key] = (points, texture, split)
    while len(_SPLITS) > 4:
        _SPLITS.pop(next(iter(_SPLITS)))
    return split
