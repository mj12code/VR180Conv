"""End-to-end conversion: flat photo -> side-by-side VR180 image of its subject."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import export, render, scene

IPD_M = 0.063
"""Default distance between the eyes, in metres."""
IPD_RANGE_MM = (60.0, 65.0)
"""Eye distances, in millimetres, offered for the viewer (Quest 3's IPD setting).

The disparity is drawn for this baseline. A viewer whose eyes are farther apart
than the picture assumes sees every point nearer, and the same angle then reads
as a smaller body, so the value should match the headset's IPD."""


def parallax_yaw_deg(distance: float, ipd_m: float = IPD_M) -> float:
    """How far each eye's view of the head turns inward, in degrees.

    An eye sits `ipd_m / 2` metres to the side. At `distance` that is an angle
    of atan((IPD/2) / distance) away from straight ahead, which is the yaw of
    one confirmation picture. The two pictures together span the parallax."""
    return math.degrees(math.atan((ipd_m / 2) / max(float(distance), 1e-3)))


OUTPUT_SIZES = {"1440x720": 720, "2160x1080": 1080, "4320x2160": 2160}
DEFAULT_OUTPUT = "4320x2160"
"""Each eye is 2160 px across 180°. A person who fills the photo then keeps
about as many pixels as the photo; a smaller preset minifies them. The angle
in the headset comes from the placement, not from this size."""
BACKGROUNDS = {
    "slate": (90, 107, 125),
    "black": (0, 0, 0),
    "green": (0, 177, 64),
}
"""Plain colours around the subject. "slate" is a calm blue-grey that separates black
hair and clothes from the background; "green" is the standard chroma-key green, to be
keyed out by a player's passthrough mode (DeoVR, SKYBOX, Finally)."""
MAX_INPUT = 2048
"""Longer side, in pixels, the photo is reduced to before it is analysed."""


@dataclass
class ConvertParams:
    output: str = DEFAULT_OUTPUT
    distance: float = 0.60
    """Distance in metres from the middle of the eyes to the subject's head.

    The GUI and `frame_body` derive this from the nearest-point distance. The
    fallback, used when the body is not framed, places the head here."""
    lat: float = 0.0
    """Where the head appears, in degrees (negative = below eye level).

    Automatic placement puts the throat at eye level and stores the resulting
    head angle here. The fallback is 0."""
    lon: float = 0.0
    scale: float = 1.0
    """Size relative to life size (as estimated from the photo)."""
    relief: float = 1.0
    """Share of the estimated depth used for the disparity (0 = flat)."""
    gain: float = 1.0
    """How many times the photo's angles are widened. 1 leaves them as shot."""
    origin: float = 0.0
    """Photo latitude, in degrees, placed at eye level. 0 is the image centre."""
    approach: float = 0.0
    """Gap between the photo's nearest point and the target near distance. 0 keeps the photo distances."""
    near: float = 0.60
    """Forward distance, in metres, of the nearest body point. 0.60 is the default."""
    photo_near: float = 0.0
    """The photo's nearest forward distance. 0 keeps the card placement."""
    background: tuple[int, int, int] = BACKGROUNDS["slate"]
    """Colour around the subject (see `BACKGROUNDS`)."""
    ipd_mm: float = IPD_M * 1000.0
    """Distance between the viewer's eyes in millimetres (see `IPD_RANGE_MM`)."""
    jpeg_quality: int = 95

    def view(self) -> render.View:
        return render.View(
            self.distance, self.lat, self.lon, self.scale, self.relief, self.gain, self.origin, self.approach,
            self.near, self.photo_near,
        )


@dataclass
class Analysis:
    """Results of the (slow) models for one photo, reusable across settings."""

    image: np.ndarray
    alpha: np.ndarray
    geometry: object
    subject: scene.Subject | None = None


@dataclass
class ConvertResult:
    sbs: np.ndarray
    left_eye: np.ndarray
    right_eye: np.ndarray
    depth: np.ndarray
    info: dict = field(default_factory=dict)

    def anaglyph(self, background: tuple[int, int, int] | None = None) -> np.ndarray:
        return export.anaglyph(self.left_eye, self.right_eye, background=background)

    def depth_preview(self) -> np.ndarray:
        return export.depth_preview(self.depth)


def check_ipd_mm(ipd_mm: float) -> float:
    """`ipd_mm` as a float, or ValueError when it is outside `IPD_RANGE_MM`."""
    value = float(ipd_mm)
    lo, hi = IPD_RANGE_MM
    if not lo <= value <= hi:
        raise ValueError(f"IPD must be between {lo:g} and {hi:g} mm: {value:g}")
    return value


def load_image(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def _fit_input(image: np.ndarray) -> np.ndarray:
    longest = max(image.shape[:2])
    if longest <= MAX_INPUT:
        return image
    scale = MAX_INPUT / longest
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def analyze(image: np.ndarray) -> Analysis:
    """Cut out the subject and estimate the photo's metric 3D geometry."""
    from . import geometry
    from .matting import estimate_mask

    image = _fit_input(image)
    return Analysis(image, estimate_mask(image), geometry.estimate_geometry(image))


def matte_frame(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """The analysed-size image, its matte, and whether it shows a face.

    The matte is None when the largest foreground is too small to place. A
    face keeps the whole matte; any other foreground keeps only its largest
    blob. MoGe is not run here."""
    from .framing import MIN_BLOB, largest_blob_mask
    from .matting import estimate_mask
    from .measure import detect_face

    image = _fit_input(image)
    alpha = estimate_mask(image)
    blob = largest_blob_mask(alpha)
    if float(blob.mean()) < MIN_BLOB:
        return image, None, False
    if detect_face(image) is not None:
        return image, alpha, True
    keep = cv2.dilate(blob.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return image, np.where(keep, alpha, 0).astype(np.float32), False


def prepare(
    image: np.ndarray, alpha: np.ndarray | None = None, fov_x: float | None = None,
) -> Analysis | None:
    """Analyse one frame, or return None when it has no foreground to place.

    `alpha`, when given, is the matte `matte_frame` already made for this
    image, and `fov_x` fixes MoGe's horizontal field of view (degrees)."""
    from . import geometry

    if alpha is None:
        image, alpha, _face = matte_frame(image)
        if alpha is None:
            return None
    else:
        image = _fit_input(image)
    return Analysis(image, alpha, geometry.estimate_geometry(image, fov_x=fov_x))


def convert(image: np.ndarray | Analysis, params: ConvertParams) -> ConvertResult:
    """Convert an RGB uint8 image, or an `Analysis` of it (see `analyze`)."""
    a = image if isinstance(image, Analysis) else analyze(image)
    if a.subject is None:
        a.subject = scene.build_subject(a.image, a.alpha, a.geometry)
    sub = a.subject
    eye = OUTPUT_SIZES[params.output]
    view = params.view()
    half = check_ipd_mm(params.ipd_mm) / 2000.0
    left = render.render_eye(sub, view, -half, eye, background=params.background)
    right = render.render_eye(sub, view, half, eye, background=params.background)

    z = sub.points[..., 2]
    shown = sub.texture[..., 3] > 127
    height_m = float(np.ptp(sub.points[..., 1][shown])) if shown.any() else 0.0
    info = {
        "input_size": a.image.shape[1::-1],
        "output_size": (eye * 2, eye),
        "photo_fov": sub.fov,
        "subject_distance_m": float(sub.anchor[2]),
        "subject_height_m": height_m,
        "depth_range_m": (float(z[shown].min()), float(z[shown].max())) if shown.any() else (0.0, 0.0),
        "head_distance_m": params.distance,
        "head_size_deg": math.degrees(2 * math.atan(0.1 * params.scale / params.distance)) * params.gain,
        "face_scale": None if sub.face_scale is None else sub.face_scale.factor,
        "face_scale_doubtful": sub.face_scale is not None and sub.face_scale.doubtful,
    }
    return ConvertResult(export.side_by_side(left, right), left, right, _depth_map(z, shown), info)


def _depth_map(z: np.ndarray, shown: np.ndarray) -> np.ndarray:
    """Nearness in 0..1 over the subject (1 = nearest), 0 elsewhere."""
    if not shown.any():
        return np.zeros(z.shape, np.float32)
    lo, hi = np.percentile(z[shown], [1, 99])
    d = np.clip((hi - z) / max(hi - lo, 1e-6), 0, 1)
    return np.where(shown, d, 0).astype(np.float32)
