"""Measure where a face appears in a side-by-side VR180 image: its direction,
angular size and stereo disparity, and the apparent distance they imply."""

from __future__ import annotations

import math
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

IPD_M = 0.063
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
YUNET_PATH = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"


class NoFaceError(RuntimeError):
    """No face was found in the left eye image."""


def yunet_model_path() -> str:
    """Path to the YuNet face detector, downloaded on first use if missing."""
    if not YUNET_PATH.exists():
        YUNET_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
    return str(YUNET_PATH)


def _create_detector(size: tuple[int, int]):
    """Build the YuNet detector with OpenCV's log level raised while it is created.

    OpenCV's DNN engine prints "Targets are not supported by the new graph engine" on every
    creation. It is harmless (the default target is used, results are unchanged) and the same on
    Windows and Linux, so only that call is silenced and other warnings stay visible."""
    logging = getattr(getattr(cv2, "utils", None), "logging", None)
    if logging is None:
        return cv2.FaceDetectorYN.create(yunet_model_path(), "", size, 0.6)
    previous = logging.getLogLevel()
    logging.setLogLevel(logging.LOG_LEVEL_ERROR)
    try:
        return cv2.FaceDetectorYN.create(yunet_model_path(), "", size, 0.6)
    finally:
        logging.setLogLevel(previous)


@dataclass
class Face:
    x: float
    y: float
    w: float
    h: float
    eye_r: tuple[float, float]
    """Subject's right eye (image left)."""
    eye_l: tuple[float, float]
    score: float
    nose: tuple[float, float] | None = None
    """Tip of the nose."""
    mouth_r: tuple[float, float] | None = None
    """Subject's right mouth corner (image left)."""
    mouth_l: tuple[float, float] | None = None

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


def detect_face(image: np.ndarray, max_side: int = 1280) -> Face | None:
    """Largest face in an RGB image, in that image's pixel coordinates."""
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    det = _create_detector((small.shape[1], small.shape[0]))
    _, faces = det.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda r: r[2] * r[3]) / np.r_[[scale] * 14, 1.0]
    point = lambda k: (float(f[k]), float(f[k + 1]))  # noqa: E731
    return Face(
        *map(float, f[:4]), eye_r=point(4), eye_l=point(6), score=float(f[14]),
        nose=point(8), mouth_r=point(10), mouth_l=point(12),
    )


def _subpixel_peak(r: np.ndarray) -> float:
    i = int(r.argmax())
    if 0 < i < len(r) - 1:
        a, b, c = r[i - 1], r[i], r[i + 1]
        denom = a - 2 * b + c
        if denom != 0:
            return float(i + 0.5 * (a - c) / denom)
    return float(i)


def horizontal_disparity(left: np.ndarray, right: np.ndarray, box, search: tuple[int, int] = (-200, 60)) -> tuple[float, float]:
    """Disparity in pixels (left x - right x; positive = crossed / nearer than
    infinity) of the region `box` = (x, y, w, h), and its match score."""
    x, y, w, h = (round(v) for v in box)
    gl = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gr = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY).astype(np.float32)
    x0 = max(0, x + search[0])
    x1 = min(gl.shape[1], x + w + search[1])
    r = cv2.matchTemplate(gr[y:y + h, x0:x1], gl[y:y + h, x:x + w], cv2.TM_CCOEFF_NORMED)[0]
    return x - (x0 + _subpixel_peak(r)), float(r.max())


def background_disparities(left: np.ndarray, right: np.ndarray, exclude: np.ndarray, patch: int = 40, step: int = 20) -> np.ndarray:
    """Disparities (px) of textured patches outside `exclude` (bool mask)."""
    gl = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gr = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gl.shape
    half = patch // 2
    out = []
    for y in range(3 * half, h - 3 * half, step):
        for x in range(3 * half + 80, w - 3 * half, step):
            if exclude[y, x]:
                continue
            t = gl[y - half:y + half, x - half:x + half]
            if t.std() < 6:
                continue
            x0, x1 = x - half - 80, x + half + 40
            r = cv2.matchTemplate(gr[y - half:y + half, x0:x1], t, cv2.TM_CCOEFF_NORMED)[0]
            if r.max() < 0.8:
                continue
            out.append(x - half - (x0 + _subpixel_peak(r)))
    return np.array(out, np.float32)


@dataclass
class ProfileSample:
    lat_deg: float
    lon_deg: float
    disparity_deg: float
    z_m: float
    """Horizontal distance implied by the disparity."""
    y_m: float
    """Height relative to eye level at that horizontal distance."""


def depth_profile(sbs: np.ndarray, mask: np.ndarray, patch: int = 40, step: int = 20,
                  search: tuple[int, int] = (-160, 40), min_score: float = 0.8) -> list[ProfileSample]:
    """Disparity of textured patches inside `mask` (the subject), with the
    horizontal distance and height each implies. In an equirectangular pair
    the longitude difference of a point is IPD / horizontal distance."""
    h, w2 = sbs.shape[:2]
    eye = w2 // 2
    deg_per_px = 180.0 / eye
    gl = cv2.cvtColor(sbs[:, :eye], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gr = cv2.cvtColor(sbs[:, eye:], cv2.COLOR_RGB2GRAY).astype(np.float32)
    half = patch // 2
    # Only patches lying wholly on the subject, so the background can't pull the match.
    inside = cv2.erode((mask > 0.5).astype(np.uint8), np.ones((patch + 1, patch + 1), np.uint8))
    out = []
    for y in range(half, h - half, step):
        for x in range(half - search[0], eye - half - search[1], step):
            if not inside[y, x]:
                continue
            t = gl[y - half:y + half, x - half:x + half]
            if t.std() < 6 or (t < 8).mean() > 0.3:
                continue
            x0 = x - half + search[0]
            r = cv2.matchTemplate(gr[y - half:y + half, x0:x + half + search[1]], t, cv2.TM_CCOEFF_NORMED)[0]
            if r.max() < min_score:
                continue
            disp = (x - half - (x0 + _subpixel_peak(r))) * deg_per_px
            if disp <= 0.05:
                continue
            lat = (0.5 - (y + 0.5) / h) * 180
            z = IPD_M / math.tan(math.radians(disp))
            out.append(ProfileSample(lat, ((x + 0.5) / eye - 0.5) * 180, disp, z, z * math.tan(math.radians(lat))))
    return out


def profile_bands(samples: list[ProfileSample], band: float = 10.0) -> list[dict]:
    """Median horizontal distance per latitude band, top to bottom."""
    lats = np.array([s.lat_deg for s in samples])
    zs = np.array([s.z_m for s in samples])
    rows = []
    for top in np.arange(90, -90, -band):
        sel = (lats <= top) & (lats > top - band)
        if sel.sum() >= 3:
            rows.append({"lat_top": float(top), "lat_bottom": float(top - band), "n": int(sel.sum()),
                         "z_m": float(np.median(zs[sel]))})
    return rows


def fit_tilt(samples: list[ProfileSample], anchor_lat: float, anchor_z: float,
             lowest_lat: float = -70.0, band: float = 10.0) -> float:
    """Tilt in degrees (positive = lower part farther) of the line through the
    anchor (the face, at `anchor_lat` and horizontal distance `anchor_z`)
    that best fits the median distance of each latitude band below it.
    Bands under `lowest_lat` are left out: there the floor dominates."""
    ya = anchor_z * math.tan(math.radians(anchor_lat))
    num = den = 0.0
    for row in profile_bands(samples, band):
        mid = (row["lat_top"] + row["lat_bottom"]) / 2
        if row["lat_top"] > anchor_lat - band / 2 or row["lat_bottom"] < lowest_lat:
            continue
        dy = row["z_m"] * math.tan(math.radians(mid)) - ya
        num += dy * (row["z_m"] - anchor_z)
        den += dy * dy
    return math.degrees(math.atan(-num / den)) if den > 0 else 0.0


@dataclass
class Measurement:
    face_box_px: tuple[float, float, float, float]
    face_lon_deg: float
    face_lat_deg: float
    face_width_deg: float
    face_height_deg: float
    eye_spacing_deg: float
    face_disparity_deg: float
    face_match_score: float
    vergence_distance_m: float
    background_disparity_deg: float | None

    def as_dict(self) -> dict:
        return asdict(self)


def measure_sbs(sbs: np.ndarray, person_mask: np.ndarray | None = None) -> Measurement:
    """Measure the largest face in a side-by-side 180x180 equirectangular image."""
    h, w2 = sbs.shape[:2]
    eye = w2 // 2
    left, right = sbs[:, :eye], sbs[:, eye:]
    deg_per_px = 180.0 / eye

    face = detect_face(left)
    if face is None:
        raise NoFaceError("no face found in the left eye")
    disp_px, score = horizontal_disparity(left, right, (face.x, face.y, face.w, face.h))
    disp_deg = disp_px * deg_per_px

    cx, cy = face.center
    bg = None
    if person_mask is not None:
        d = background_disparities(left, right, person_mask > 0.5)
        bg = float(np.median(d) * deg_per_px) if len(d) else None

    return Measurement(
        face_box_px=(face.x, face.y, face.w, face.h),
        face_lon_deg=(cx / eye - 0.5) * 180,
        face_lat_deg=(0.5 - cy / h) * 180,
        face_width_deg=face.w * deg_per_px,
        face_height_deg=face.h * deg_per_px,
        eye_spacing_deg=(face.eye_l[0] - face.eye_r[0]) * deg_per_px,
        face_disparity_deg=disp_deg,
        face_match_score=score,
        vergence_distance_m=IPD_M / math.tan(math.radians(disp_deg)) if disp_deg > 0 else math.inf,
        background_disparity_deg=bg,
    )
