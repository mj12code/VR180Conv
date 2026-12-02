"""Render the subject from each eye into a 180x180 degree equirectangular
image (OpenGL via moderngl).

Every eye keeps the photo's latitude until automatic placement opens it.
That placement brings every point the same number of metres closer, along
its own photo ray, until the nearest body point is 0.60 m in front of the
eyes. That is the real body moved toward the viewer, so the depth between two
points stays its estimated size in metres. Every angle then opens by one
factor until the body has the height its real size has after that move.
Seen from the middle of the eyes the picture is still the photo; seen from
each eye, the angle and the distance of a part agree, so the head looks its
real size and the face keeps its real roundness. An eye then takes the
longitude of the ray from that eye, so a closer point, and a point farther
above or below the horizon, moves inward.

`render_turned` is a separate preview: the same centered mesh, yawed about the
head and drawn in perspective, once with the photo and once as a smooth shade.
It is not the VR180 picture."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import cv2
import numpy as np

from . import layers
from .scene import Subject

FAR = 100.0
NEAR = 0.05

_VERTEX = """
#version 330
in vec3 in_pos;
in vec2 in_uv;
out vec2 uv;
out float z_fwd;
uniform float far;
void main() {
    float r = length(in_pos);
    float lon = atan(in_pos.x, in_pos.z);
    float lat = asin(clamp(in_pos.y / r, -1.0, 1.0));
    float k = 1.5707963267948966;
    float x = in_pos.z > 0.0 ? lon / k : 4.0;
    gl_Position = vec4(x, lat / k, r / far * 2.0 - 1.0, 1.0);
    uv = in_uv;
    z_fwd = in_pos.z;
}
"""

_FRAGMENT = """
#version 330
in vec2 uv;
layout(location = 0) out vec4 color;
uniform sampler2D tex;
uniform float feather;
void main() {
    vec4 c = texture(tex, uv);
    vec2 border = min(uv, 1.0 - uv) / feather;
    c.a *= smoothstep(0.0, 1.0, min(border.x, border.y));
    if (c.a < 0.004) discard;
    color = c;
}
"""

_PERSPECTIVE_VERTEX = """
#version 330
in vec3 in_pos;
in vec3 in_nrm;
in vec2 in_uv;
in float in_edge;
out vec3 nrm;
out vec2 uv;
out float edge;
uniform float far;
uniform float fov_y;
uniform float aspect;
void main() {
    float z = in_pos.z;
    float f = 1.0 / tan(fov_y * 0.5);
    float q = z / far * 2.0 - 1.0;
    gl_Position = vec4(f * in_pos.x / aspect, f * in_pos.y, q * z, z);
    nrm = in_nrm;
    uv = in_uv;
    edge = in_edge;
}
"""

_PERSPECTIVE_FRAGMENT = """
#version 330
in vec3 nrm;
in vec2 uv;
in float edge;
layout(location = 0) out vec4 color;
layout(location = 1) out vec4 shade;
layout(location = 2) out vec4 mark;
uniform sampler2D tex;
uniform float feather;
uniform vec3 albedo;
uniform vec3 key_dir;
uniform vec3 fill_dir;
void main() {
    vec4 c = texture(tex, uv);
    vec2 border = min(uv, 1.0 - uv) / feather;
    c.a *= smoothstep(0.0, 1.0, min(border.x, border.y));
    if (c.a < 0.004) discard;
    color = c;
    vec3 n = normalize(nrm);
    float lambert = 0.34 + 0.70 * max(dot(n, key_dir), 0.0) + 0.25 * max(dot(n, fill_dir), 0.0);
    shade = vec4(albedo * lambert, c.a);
    mark = vec4(edge, edge, edge, c.a);
}
"""

_gl_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="moderngl")
"""All GL work runs on this one thread (an OpenGL context is bound to the
thread that created it; Gradio's worker threads change from call to call)."""
_ctx = None


def _context():
    global _ctx
    import moderngl

    if _ctx is None:
        _ctx = moderngl.create_standalone_context()
    return _ctx


@dataclass(frozen=True)
class View:
    """Where the subject is placed in front of the viewer."""

    distance: float = 0.5
    """Distance in metres from the middle of the eyes to the anchor (the head)."""
    lat: float = 0.0
    """Where the anchor appears, in degrees (negative = below eye level)."""
    lon: float = 0.0
    scale: float = 1.0
    """Size relative to life size (as estimated from the photo)."""
    relief: float = 1.0
    """Share of the estimated depth used for the disparity (0 = a flat card).

    With automatic placement, 1 keeps the estimated depth in metres."""
    gain: float = 1.0
    """How far latitudes are opened around `origin`.

    Automatic placement sets this so the body subtends the same angle as its
    real size viewed from 0.60 m. It can be below 1 when the photo was taken
    from closer than that. Nothing shrinks it to fit an 80 degree view.
    Longitude is multiplied by
    this and then by 1/cos(latitude), so a part you turn to look at keeps its
    width. The forward distance stays, and the ray gets longer, so a higher
    face does not swing toward the eyes."""
    origin: float = 0.0
    """Photo latitude, in degrees, that sits at eye level after the widening.

    Zero keeps the image centre at eye level. The automatic placement puts the
    throat here, then lowers this value when the legs would otherwise drop out
    of the front view. That shift is a turn of the whole picture, the same in
    every direction: it does not push the lower body back in depth."""
    approach: float = 0.0
    """Gap, in metres, between the photo's nearest body point and 0.60 m.

    Used when `photo_near` is 0. Every point comes this many metres closer
    along its photo ray. Zero, with `photo_near` also 0, keeps the photo
    distances and places the subject on the ray-based card."""
    near: float = 0.60
    """Forward distance, in metres, of the nearest body point.

    Ignored unless `photo_near` is set. 0.60 is the automatic distance."""
    photo_near: float = 0.0
    """The photo's nearest forward distance, in metres.

    When this is set, every point comes ``photo_near - near`` metres closer
    along its photo ray, so the nearest point is `near` metres away. Zero
    selects the card, or the `approach` move when that is not zero."""


def _moved_anchor(anchor: np.ndarray, shift: float) -> np.ndarray:
    """The anchor in the viewer frame (y up) after coming `shift` metres closer on its photo ray."""
    a = np.asarray(anchor, np.float64)
    z = max(float(a[2]) - float(shift), NEAR)
    f = z / max(float(a[2]), 1e-6)
    return np.array([a[0] * f, -a[1] * f, z])


STEP_SLOPE = 4.0
"""Depth change per unit of sideways distance above which neighbouring pixels
are taken to be on different surfaces (the face in front of the hair)."""
STEP_SMOOTH = 1.2
"""Blur (output pixels) applied along depth steps."""
STEP_REACH = 4
"""Pixels searched beyond a step for the far side's colour; the depth edge can
sit a pixel or two off the colour edge."""


NEAR_BODY_M = 0.60
"""Forward distance, in metres, of the nearest body point after automatic placement."""
BODY_FLOOR_DEG = -85.0
"""Lowest latitude kept for the legs.

Past this the legs leave the front hemisphere. The view then turns down, just
enough to bring them back, instead of stretching them off the sphere."""
THROAT_BELOW_CHIN = 0.2
"""How far below the chin the eye-level point sits, as a fraction of the face height."""


def _nearest_body_z(subject: Subject) -> float | None:
    """Forward distance of the nearest body point, ignoring the closest 2 percent.

    A few pixels with a broken depth would otherwise pull the whole body onto the
    camera. The 2nd percentile is the front of the remaining surface."""
    z = subject.points[..., 2]
    shown = (subject.texture[..., 3] > 127) & np.isfinite(z) & (z > 1e-3)
    if int(shown.sum()) < 20:
        return None
    return float(np.percentile(z[shown], 2))


def frame_body(
    subject: Subject, near_m: float = NEAR_BODY_M, throat_deg: float | None = None,
) -> tuple[float, float, float, float, float, float, float]:
    """Put the nearest body point on its ray at `near_m` and open to life size there.

    Returns `(distance, lat, lon, scale, gain, origin, approach)`.
    Every point comes ``z_near - near_m`` metres closer along its photo ray,
    so the front's forward distance becomes `near_m`, `x/z` stays the photo's
    and depth differences keep their size in metres. `gain` then opens every
    angle by one factor until the head's height matches its real size after
    that same move (`_life_size_gain`). It is not pulled back to fit 80
    degrees. `scale` stays 1.
    `distance`, `lat` and `lon` are the head after that aim. With `throat_deg`
    omitted, the throat sits at eye level, then `origin` drops when the legs
    would pass below `BODY_FLOOR_DEG`. Passing `throat_deg` puts the throat at
    that viewing latitude instead."""
    near_m = max(float(near_m), 1e-3)
    z_near = _nearest_body_z(subject)
    a = subject.anchor.astype(np.float64)
    if z_near is None or a[2] < 1e-3:
        return near_m, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0
    approach = z_near - near_m
    gain = _life_size_gain(subject, z_near, near_m)
    scale = 1.0
    photo = _throat_photo_lat(subject)
    if throat_deg is None or photo is None:
        origin = _eye_level_origin(subject, gain)
    else:
        origin = float(photo - float(throat_deg) / gain)
    distance, lat, lon = _posed_anchor(_moved_anchor(a, approach), gain, origin)
    return distance, lat, lon, scale, gain, origin, approach


def frame_blob(
    subject: Subject, near_m: float = NEAR_BODY_M, center_deg: float | None = None,
) -> tuple[float, float, float, float, float, float, float]:
    """Place a foreground that has no face.

    The nearest point still lands at `near_m`, and the opening is still the
    blob's own metric size at that distance. The vertical centre of the blob
    sits at eye level, or at `center_deg` when that is given. The anchor is
    whatever the caller stored (the blob's centroid, not the top of a head)."""
    near_m = max(float(near_m), 1e-3)
    z_near = _nearest_body_z(subject)
    a = subject.anchor.astype(np.float64)
    if z_near is None or a[2] < 1e-3:
        return near_m, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0
    approach = z_near - near_m
    gain = _life_size_gain(subject, z_near, near_m)
    photo = _blob_center_photo_lat(subject)
    if photo is None:
        origin = 0.0
    elif center_deg is None:
        origin = photo
    else:
        origin = float(photo - float(center_deg) / gain)
    distance, lat, lon = _posed_anchor(_moved_anchor(a, approach), gain, origin)
    return distance, lat, lon, 1.0, gain, origin, approach


def _blob_center_photo_lat(subject: Subject) -> float | None:
    """Photo latitude, in degrees, of the vertical middle of the visible blob."""
    shown = subject.texture[..., 3] > 127
    rows = np.nonzero(shown.any(axis=1))[0]
    if len(rows) == 0:
        return None
    y = (int(rows[0]) + int(rows[-1])) // 2
    lat = _latitudes(subject.points)
    y0, y1 = max(0, y - 1), min(shown.shape[0], y + 2)
    vals = lat[y0:y1][shown[y0:y1]]
    if vals.size == 0:
        return None
    return float(np.median(vals))


def _posed_anchor(anchor_v: np.ndarray, gain: float, origin_deg: float) -> tuple[float, float, float]:
    """Slant range and latitude/longitude, in degrees, after widening one point."""
    rad = float(np.linalg.norm(anchor_v))
    if rad < 1e-8:
        return NEAR_BODY_M, 0.0, 0.0
    photo_lat = math.asin(float(np.clip(anchor_v[1] / rad, -1.0, 1.0)))
    photo_lon = math.atan2(float(anchor_v[0]), float(anchor_v[2]))
    origin = math.radians(origin_deg)
    lat = float(_placed_latitude(photo_lat, gain, origin))
    lon = float(np.clip(
        photo_lon * _longitude_factor(photo_lat, gain, origin),
        -math.radians(89.0), math.radians(89.0),
    ))
    forward = max(float(anchor_v[2]), NEAR)
    distance = forward / max(math.cos(lat) * math.cos(lon), 1e-3)
    return distance, math.degrees(lat), math.degrees(float(lon))


def _latitudes(points: np.ndarray, z: np.ndarray | None = None) -> np.ndarray:
    """Latitude in degrees. `z` replaces the forward distance when given."""
    zz = points[..., 2] if z is None else z
    y_up = -points[..., 1]
    rad = np.sqrt(points[..., 0] ** 2 + y_up ** 2 + zz ** 2)
    return np.degrees(np.arcsin(np.clip(y_up / np.maximum(rad, 1e-9), -1.0, 1.0)))


def _life_size_gain(subject: Subject, z_near: float, near_m: float = NEAR_BODY_M) -> float:
    """Open the photo until the head's height matches life size at `near_m`.

    Life size keeps each point's x and y and moves z until the nearest point
    is `near_m` away. The renderer moves each point by the same distance, but
    along its photo ray, so the picture keeps the photo's proportions while
    every part sits at the distance this angle was measured for.
    The gain is the head's latitude span at life size divided by its span in
    the photo (the face box; the whole subject when there is no face). One
    gain opens the whole picture, so the input's proportions are kept. The
    whole body's span was used before: a long body's life-size angles grow
    slower than its size (an arctangent), so that gain was too small for the
    head, and a full-length subject's head came out at 0.8 of life size.
    Both spans use the 2nd and 98th percentiles, so one stray point cannot
    set the size. The gain may be below 1 when the photo is already larger
    than life size at that distance. Nothing pulls it back to fit an 80
    degree view."""
    z = subject.points[..., 2]
    shown = (subject.texture[..., 3] > 127) & np.isfinite(z) & (z > 1e-3)
    head = shown & _head_mask(subject)
    if int(head.sum()) >= 20:
        # The head is shown face on at eye level, at its forward distance after
        # the move: its life-size angle is its real height over that distance,
        # not the angle it would fill high above the camera's axis.
        photo = np.radians(_latitudes(subject.points)[head])
        up = -subject.points[..., 1][head]
        photo_lo, photo_hi = np.percentile(photo, [2, 98])
        up_lo, up_hi = np.percentile(up, [2, 98])
        span = float(photo_hi - photo_lo)
        forward = max(float(np.median(z[head])) - (z_near - near_m), NEAR)
        if span > 1e-4:
            return float(up_hi - up_lo) / forward / span
    if int(shown.sum()) < 20:
        return 1.0
    photo = _latitudes(subject.points)[shown]
    z_life = np.maximum(z - (z_near - near_m), NEAR)
    life = _latitudes(subject.points, z_life)[shown]
    photo_lo, photo_hi = np.percentile(photo, [2, 98])
    life_lo, life_hi = np.percentile(life, [2, 98])
    span = float(photo_hi - photo_lo)
    if span < 0.5:
        return 1.0
    return float(life_hi - life_lo) / span


def _head_mask(subject: Subject) -> np.ndarray:
    """The detected face box as a mask (all False without a face)."""
    from vr180conv.measure import detect_face

    h, w = subject.texture.shape[:2]
    mask = np.zeros((h, w), bool)
    face = detect_face(subject.texture[..., :3])
    if face is None:
        return mask
    y0, y1 = int(max(0, math.floor(face.y))), int(min(h, math.ceil(face.y + face.h)))
    x0, x1 = int(max(0, math.floor(face.x))), int(min(w, math.ceil(face.x + face.w)))
    mask[y0:y1, x0:x1] = True
    return mask


def _window_lat(lat: np.ndarray, shown: np.ndarray, x: float, y: float) -> float | None:
    """Median photo latitude of the subject pixels in a small window."""
    h, w = lat.shape
    yy = int(np.clip(round(y), 0, h - 1))
    xx = int(np.clip(round(x), 0, w - 1))
    rows = slice(max(0, yy - 3), min(h, yy + 4))
    cols = slice(max(0, xx - 3), min(w, xx + 4))
    mask = shown[rows, cols]
    if int(mask.sum()) < 5:
        return None
    return float(np.median(lat[rows, cols][mask]))


def _throat_photo_lat(subject: Subject) -> float | None:
    """Photo latitude of the throat, in degrees, before it is aimed at the viewer."""
    from vr180conv.measure import detect_face

    face = detect_face(subject.texture[..., :3])
    if face is None:
        return None
    lat = _latitudes(subject.points)
    shown = subject.texture[..., 3] > 127
    x = face.x + face.w / 2
    throat = _window_lat(lat, shown, x, face.y + face.h * (1.0 + THROAT_BELOW_CHIN))
    if throat is None:
        throat = _window_lat(lat, shown, x, face.y + face.h)
    return throat


def throat_latitude(subject: Subject, gain: float, origin: float) -> float:
    """Viewing latitude of the throat, in degrees, after widening around `origin`."""
    photo = _throat_photo_lat(subject)
    if photo is None or gain == 0.0:
        return 0.0
    return float((photo - origin) * gain)


def _eye_level_origin(subject: Subject, gain: float) -> float:
    """Photo latitude that should sit at eye level, in degrees.

    The throat is the target. Moving along rays does not change that latitude.
    If widening around it would drop the legs past `BODY_FLOOR_DEG`, the origin
    moves down so the picture turns down with it and the legs stay in view."""
    throat = _throat_photo_lat(subject)
    if throat is None:
        return 0.0
    lat = _latitudes(subject.points)
    shown = subject.texture[..., 3] > 127
    low = float(np.percentile(lat[shown], 1)) if shown.any() else throat
    dropped = (low - throat) * gain
    if dropped < BODY_FLOOR_DEG:
        throat = throat - (BODY_FLOOR_DEG - dropped) / gain
    return float(throat)


def _longitude_factor(
    photo_lat: np.ndarray | float, gain: float, origin: float = 0.0,
) -> np.ndarray | float:
    """Scale a photo longitude so the width you see, after opening the latitude, matches.

    On the sphere the width you see when you look at a latitude is the stored
    longitude times cos(latitude). Opening only the latitude would shrink that
    width. Dividing by the new cosine, and multiplying by the photo's, undoes it.
    `origin` is the photo latitude that stays at eye level, in radians."""
    placed = _placed_latitude(photo_lat, gain, origin)
    factor = gain * np.cos(photo_lat) / np.maximum(np.cos(placed), 0.2)
    if np.isscalar(photo_lat):
        return float(factor)
    return factor


def _placed_latitude(photo_lat: np.ndarray | float, gain: float, origin: float = 0.0) -> np.ndarray:
    """Latitude after opening around `origin`. Both arguments are radians."""
    placed = (np.asarray(photo_lat, np.float64) - origin) * gain
    return np.clip(placed, -math.radians(89.0), math.radians(89.0))


def _widen_angles(placed: np.ndarray, gain: float, origin: float = 0.0) -> np.ndarray:
    """Open the photo's angles around `origin`, keeping each point's forward distance.

    `origin` is the photo latitude, in radians, that stays at eye level.
    The ray gets longer as the point leaves the forward axis, so the face does
    not swing toward the eyes. Longitude is multiplied by `_longitude_factor`
    and kept inside the front hemisphere, so a wide point low in the frame
    stays in front of the eyes instead of wrapping behind them."""
    rad = np.linalg.norm(placed, axis=1)
    ok = rad > 1e-8
    out = placed.copy()
    photo_lat = np.arcsin(np.clip(placed[ok, 1] / rad[ok], -1.0, 1.0))
    photo_lon = np.arctan2(placed[ok, 0], placed[ok, 2])
    lat = _placed_latitude(photo_lat, gain, origin)
    lon = np.clip(
        photo_lon * _longitude_factor(photo_lat, gain, origin),
        -math.radians(89.0), math.radians(89.0),
    )
    cos_lat = np.cos(lat)
    forward = np.maximum(placed[ok, 2], NEAR)
    new_r = forward / np.maximum(cos_lat * np.cos(lon), 1e-3)
    out[ok, 0] = np.sin(lon) * cos_lat * new_r
    out[ok, 1] = np.sin(lat) * new_r
    out[ok, 2] = np.cos(lon) * cos_lat * new_r
    return out


def center_points(subject: Subject, view: View) -> np.ndarray:
    """Subject points in the viewer frame (x right, y up, z forward, origin at
    the middle of the eyes), before the eyes move apart.

    With `view.photo_near` or `view.approach` set, every point comes the same
    number of metres closer along its photo ray until the nearest body point is
    `view.near` (or 0.60 m) away. The camera-frame z is the estimated depth,
    and the point stays on the photo ray. Without either, that z only changes
    the relief of the ray-based card."""
    p = subject.points.reshape(-1, 3).astype(np.float64)
    z = p[:, 2:3]
    a = subject.anchor.astype(np.float64)
    if view.photo_near > 0.0 or view.approach != 0.0:
        return _approached_points(p, z, a, view)
    card = p * (a[2] / np.maximum(p[:, 2:3], 1e-6))
    gain = view.gain if view.gain else 1.0
    origin = math.radians(view.origin)
    lat = origin + math.radians(view.lat) / gain
    lon = math.radians(view.lon) / _longitude_factor(lat, gain, origin)
    # `view.distance` is the head after widening. The card is placed before
    # that, at the same forward distance on a shorter ray.
    forward = view.distance * math.cos(math.radians(view.lat)) * math.cos(math.radians(view.lon))
    pre_r = forward / max(math.cos(lat) * math.cos(lon), 1e-3)
    target = pre_r * np.array([math.cos(lat) * math.sin(lon), math.sin(lat), math.cos(lat) * math.cos(lon)])
    c = (card - a) * view.scale * np.array([1.0, -1.0, 1.0]) + target
    radius = np.linalg.norm(c, axis=1, keepdims=True)
    placed = c / radius * np.maximum(radius + view.relief * view.scale * (z - a[2]), NEAR)
    if gain != 1.0 or view.origin != 0.0:
        placed = _widen_angles(placed, gain, origin)
    return placed


def _approached_points(p: np.ndarray, z: np.ndarray, anchor: np.ndarray, view: View) -> np.ndarray:
    """Viewer-frame points after moving each point along its photo ray.

    The nearest body point's forward distance becomes `view.near` (0.60 m when
    only `approach` is set) and every other point comes the same number of
    metres closer, so x/z stays the photo's and a depth difference keeps its
    size in metres. Scaling the distances instead would shrink the body by
    `near / z_near` while `gain` opens it to life size: the angles would then
    belong to a farther, larger body than the disparity shows, and the depth
    would flatten by 1/gain. Relief blends the depth toward the head before
    that move. The head is then put at the requested pose and the throat aim
    keeps each point's forward distance."""
    gain = view.gain if view.gain else 1.0
    origin = math.radians(view.origin)
    z_col = z.reshape(-1)
    if view.photo_near > 0.0:
        shift = max(view.photo_near, 1e-3) - max(view.near, 1e-3)
    else:
        shift = view.approach
    z_src = np.maximum(p[:, 2], 1e-6)
    z_draw = np.maximum(anchor[2] + view.relief * (z_col - anchor[2]), 1e-3)
    moved_z = np.maximum(z_draw - shift, NEAR)
    cloud = np.column_stack((p[:, 0] / z_src * moved_z, -(p[:, 1] / z_src) * moved_z, moved_z))
    anchor_v = _moved_anchor(anchor, shift)
    cloud = anchor_v + view.scale * (cloud - anchor_v)
    lat = origin + math.radians(view.lat) / gain
    lon = math.radians(view.lon) / _longitude_factor(lat, gain, origin)
    forward = view.distance * math.cos(math.radians(view.lat)) * math.cos(math.radians(view.lon))
    pre_r = forward / max(math.cos(lat) * math.cos(lon), 1e-3)
    target = pre_r * np.array([math.cos(lat) * math.sin(lon), math.sin(lat), math.cos(lat) * math.cos(lon)])
    placed = cloud + (target - anchor_v)
    if gain != 1.0 or view.origin != 0.0:
        placed = _widen_angles(placed, gain, origin)
    return placed


def eye_points(subject: Subject, view: View, eye_x: float) -> np.ndarray:
    """Where each point is drawn for an eye `eye_x` metres to the right of centre.

    Latitude is the centre view's, so it matches the photo. Longitude is the
    ray from this eye, ``atan2(x - eye_x, z)``. Using the full distance instead
    of ``z`` leaves the picture short of the inward shift a real lens records
    once the point is above or below the horizon, and the face then reads as
    farther away than it is. The length is the real distance from the eye."""
    q = center_points(subject, view)
    dist = np.linalg.norm(q, axis=1)
    lat = np.arcsin(np.clip(q[:, 1] / np.maximum(dist, 1e-8), -1.0, 1.0))
    lon = np.arctan2(q[:, 0] - eye_x, q[:, 2])
    eye_dist = np.linalg.norm(q - np.array([eye_x, 0.0, 0.0]), axis=1)
    cos_lat = np.cos(lat)
    direction = np.stack([np.sin(lon) * cos_lat, np.sin(lat), np.cos(lon) * cos_lat], axis=1)
    return (direction * eye_dist[:, None]).astype(np.float32)


def yaw_about(points: np.ndarray, origin: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Rotate `points` about the vertical axis through `origin`.

    Positive yaw moves a point that sits in front of `origin` (smaller z)
    toward -x, the viewer's left. The origin itself stays put."""
    yaw = math.radians(float(yaw_deg))
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(points, np.float64) - np.asarray(origin, np.float64)
    out = np.empty(d.shape, np.float64)
    out[..., 0] = d[..., 0] * c + d[..., 2] * s
    out[..., 1] = d[..., 1]
    out[..., 2] = -d[..., 0] * s + d[..., 2] * c
    return out + np.asarray(origin, np.float64)


def _steps(subject: Subject, tri: np.ndarray) -> np.ndarray:
    """Triangles that span a depth step rather than a sloping surface."""
    h, w = subject.texture.shape[:2]
    f_px = w / (2 * math.tan(math.radians(subject.fov[0]) / 2))
    z = subject.points[..., 2].ravel()[tri]
    pixel_m = z.min(1) / f_px
    return (z.max(1) - z.min(1)) > STEP_SLOPE * pixel_m * math.sqrt(2)


def _beyond(subject: Subject, tri: np.ndarray) -> np.ndarray:
    """For each step triangle, the nearest pixel (within STEP_REACH) that lies
    on its far side and off the step's edge, where colours are mixed."""
    h, w = subject.texture.shape[:2]
    zs = subject.points[..., 2]
    z = zs.ravel()[tri]
    rows = np.arange(len(tri))
    far = tri[rows, z.argmax(1)].astype(np.int64)
    floor = (z.max(1) + z.min(1)) / 2
    edge = np.zeros(h * w, bool)
    edge[tri.ravel()] = True
    edge = edge.reshape(h, w)
    usable = (subject.texture[..., 3] > 128) & ~edge
    fi, fj = np.divmod(far, w)
    pick = far.copy()
    todo = np.ones(len(tri), bool)
    r = STEP_REACH
    offsets = sorted(((i, j) for i in range(-r, r + 1) for j in range(-r, r + 1)), key=lambda o: o[0] ** 2 + o[1] ** 2)
    for di, dj in offsets[1:]:
        if not todo.any():
            break
        i, j = np.clip(fi + di, 0, h - 1), np.clip(fj + dj, 0, w - 1)
        ok = todo & usable[i, j] & (zs[i, j] >= floor)
        pick[ok] = i[ok] * w + j[ok]
        todo &= ~ok
    return pick


def face_mask(image: np.ndarray) -> np.ndarray | None:
    """Bool mask of the detected face box, where depth steps are not repainted.

    The box runs from the brows to the chin and from cheek to cheek, so the
    nose's step does not repaint the far eye. It is not widened: a hand
    under the chin or beside the cheek, the neck and the hair are separate
    surfaces, and their steps must be cut like any other. A widened box left
    the cells between the fingers and the hair behind them stretched across
    the step, and each finger's edge was drawn a second time at the hair's
    disparity."""
    from .measure import detect_face

    face = detect_face(image[..., :3])
    if face is None:
        return None
    h, w = image.shape[:2]
    x0 = max(0, math.floor(face.x))
    x1 = min(w, math.ceil(face.x + face.w))
    y0 = max(0, math.floor(face.y))
    y1 = min(h, math.ceil(face.y + face.h))
    if x1 <= x0 or y1 <= y0:
        return None
    mask = np.zeros((h, w), bool)
    mask[y0:y1, x0:x1] = True
    return mask


def _outside_face(step: np.ndarray, tri: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Drop step triangles that lie wholly inside the face."""
    if mask is None:
        return step
    return step & ~mask.ravel()[tri].all(axis=1)


def _triangles(visible: np.ndarray) -> np.ndarray:
    """Vertex indices (T x 3) of the grid cells that touch a visible pixel."""
    h, w = visible.shape
    some = visible[:-1, :-1] | visible[:-1, 1:] | visible[1:, :-1] | visible[1:, 1:]
    i, j = np.nonzero(some)
    a = i * w + j
    b = a + 1
    c = a + w
    d = c + 1
    return np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)]).astype(np.uint32)


def _uv(h: int, w: int) -> np.ndarray:
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    return np.stack(np.broadcast_arrays(u[None], v[:, None]), -1).reshape(-1, 2)


def _equirect_lonlat(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude in radians for (N, 3) viewer-frame positions."""
    p = np.asarray(positions, np.float64).reshape(-1, 3)
    rad = np.maximum(np.linalg.norm(p, axis=1), 1e-8)
    lon = np.arctan2(p[:, 0], p[:, 2])
    lat = np.arcsin(np.clip(p[:, 1] / rad, -1.0, 1.0))
    return lon, lat


def _signed_area(x: np.ndarray, y: np.ndarray, tri: np.ndarray) -> np.ndarray:
    tx, ty = x[tri], y[tri]
    return (tx[:, 1] - tx[:, 0]) * (ty[:, 2] - ty[:, 0]) - (ty[:, 1] - ty[:, 0]) * (tx[:, 2] - tx[:, 0])


def _folded(center_pos: np.ndarray, eye_pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Triangles that face away from this eye: the part of a surface that a
    nearer part of it passes in front of. They are hidden, so they are dropped."""
    lon_c, lat_c = _equirect_lonlat(center_pos)
    lon_e, lat_e = _equirect_lonlat(eye_pos)
    ac = _signed_area(lon_c, lat_c, tri)
    ae = _signed_area(lon_e, lat_e, tri)
    if len(ac) > 0 and float(np.median(ac)) < 0.0:
        ae = -ae
    return ae <= 0.0


def _surface_mesh(
    texture: np.ndarray,
    positions: np.ndarray,
    center_pos: np.ndarray | None = None,
    minimum_alpha: int = 4,
):
    """Equirectangular mesh: vertices `(N, 5)` (xyz + uv) and the triangles
    that face the eye.

    Every cell that touches a pixel of the matte above `minimum_alpha` is
    drawn: a depth step is not cut here, the two surfaces of `occlusion_layers`
    are continuous."""
    h, w = texture.shape[:2]
    verts = np.hstack([np.asarray(positions, np.float32).reshape(-1, 3), _uv(h, w)])
    tri = _triangles(texture[..., 3] > minimum_alpha)
    if len(tri) == 0:
        return verts, tri
    if center_pos is not None:
        tri = tri[~_folded(center_pos, positions, tri)]
    return verts, tri


@dataclass(frozen=True)
class Layers:
    """What one view draws: the base surface (the far surface continued under
    each near edge) and, over it, the near surface with its matte."""

    base: Subject
    near: Subject | None
    label: np.ndarray | None
    """Uint8 per photo pixel: 1 where the base shows the far surface, 2 where it is
    the near surface itself past that. A cell with both is the step between the two
    depths. It is drawn, hidden under the near layer, and is not a stretch to look at."""


LAYER_LIFT_M = 0.002
"""The near layer sits this much in front of the base it overlaps, so it wins the depth test."""
BASE_BEHIND_M = 0.004
"""The far surface is kept at least this far behind the near surface on every ray
(twice the lift): continued under a near edge it could otherwise pass in front of it."""
OVERLAP_PX = 3
"""How far the near layer reaches past the far surface's continuation."""
MARGIN_SAFETY = 1.25
"""The far surface is continued under a near edge this many times the farthest that edge moves."""
REACH_FLOOR_PX = 3


def _rays(subject: Subject) -> np.ndarray:
    return subject.points / np.maximum(subject.points[..., 2:3], 1e-6)


def _reach_px(subject: Subject, cliffs: layers.Cliffs, center, place_eyes) -> int:
    """How far, in photo pixels, a near edge moves against the far surface on its
    ray between the centre view and the eyes (the widest gap that opens), with a margin."""
    rays = _rays(subject)
    near = replace(subject, points=(rays * cliffs.z_near[..., None]).astype(np.float32))
    far = replace(subject, points=(rays * cliffs.z_far[..., None]).astype(np.float32))
    h, w = cliffs.core.shape
    lon_c, _ = _equirect_lonlat(center(subject))
    step = np.abs(np.diff(lon_c.reshape(h, w), axis=1))
    per_px = float(np.median(step[cliffs.core[:, 1:]])) if cliffs.core[:, 1:].any() else float(np.median(step))
    shift = 0.0
    for place in place_eyes:
        lon_n, _ = _equirect_lonlat(place(near))
        lon_f, _ = _equirect_lonlat(place(far))
        gap = np.abs(lon_n - lon_f).reshape(h, w)[cliffs.core]
        shift = max(shift, float(np.percentile(gap, 99)))
    reach = int(math.ceil(MARGIN_SAFETY * shift / max(per_px, 1e-9))) + 2
    return int(np.clip(reach, REACH_FLOOR_PX, cliffs.reach - layers.CONTEXT_PX // 2))


def occlusion_layers(subject: Subject, center, place_eyes, matte=None, colour=None, layered: bool = True) -> Layers:
    """Base and near layers for the eyes that `place_eyes` position.

    `center(s)` and each `place(s)` map a subject's points into the viewer
    frame. Where the photo has a near part in front of a far one
    (`layers.find_cliffs`), the base shows the far surface (depth and colour
    from far pixels only) under the near part's edge, as far in as that edge
    moves for these eyes, and the near layer draws the edge over it with its
    matte. Both eyes see the same far surface, so the strip that opens beside
    an occluder has the far colour in each eye. Elsewhere the base is the
    subject as estimated. With `layered` False the subject is drawn as one
    surface, which is the reference for what the two layers add."""
    split = None
    if layered:
        split = layers.split_subject(subject.texture, subject.points, subject.fov[0], matte, colour)
    if split is None:
        return Layers(subject, None, None)
    c = split.cliffs
    reach = _reach_px(subject, c, center, place_eyes)
    shown = c.band | (c.near & (c.distance <= reach))
    far_rgb = split.far_rgb(reach)
    rays = _rays(subject)
    z = subject.points[..., 2]

    near_depth = np.where(c.near & ~c.band, z, c.z_near)
    base_tex = subject.texture.copy()
    base_tex[shown, :3] = far_rgb[shown]
    base_z = np.where(shown, np.maximum(c.z_far, near_depth + BASE_BEHIND_M), z)
    base = replace(subject, points=(rays * base_z[..., None]).astype(np.float32), texture=base_tex)
    label = np.where(shown, 1, np.where(c.near, 2, 0)).astype(np.uint8)

    region = c.band | (c.near & (c.distance <= reach + OVERLAP_PX))
    colour_near = split.near_colour(far_rgb)
    alpha = np.where(region, split.alpha, 0.0) * (subject.texture[..., 3].astype(np.float32) / 255.0)
    near_z = (near_depth - LAYER_LIFT_M).astype(np.float32)
    near_tex = np.dstack([
        np.clip(colour_near + 0.5, 0, 255).astype(np.uint8),
        np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8),
    ])
    near = replace(subject, points=(rays * near_z[..., None]).astype(np.float32), texture=near_tex)
    return Layers(base, near, label)


def _hidden_cells(tri: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Base triangles with a pixel that shows the far surface and one that is
    the near surface past it: the step between the two depths, under the near layer."""
    labels = label.ravel()[tri]
    return (labels == 1).any(axis=1) & (labels == 2).any(axis=1)


def _near_mesh(near: Subject, positions: np.ndarray, center_pos: np.ndarray):
    """The near layer's mesh, without the triangles that fold away from the eye."""
    return _surface_mesh(near.texture, positions, center_pos, minimum_alpha=0)


def _paint_equirect(
    base_texture: np.ndarray,
    verts: np.ndarray,
    tri: np.ndarray,
    size: int,
    supersample: int,
    feather: float,
    background: tuple[int, int, int],
    near: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    n = size * supersample
    raw = _gl_thread.submit(_draw, base_texture, verts, tri, n, feather, near).result()
    if supersample > 1:
        raw = cv2.resize(raw, (size, size), interpolation=cv2.INTER_AREA)
    return _composite(raw, background)


def eye_meshes(subject: Subject, center, place, place_eyes, matte=None, colour=None, layered: bool = True):
    """The drawn layers of one view: `[(texture, centre positions, eye positions, triangles,
    hidden)]`, base first, then the near layer (if any). `hidden` flags the triangles
    that lie under the near layer."""
    layer = occlusion_layers(subject, center, place_eyes, matte, colour, layered)
    base = layer.base
    center_pos = center(base)
    verts, tri = _surface_mesh(base.texture, place(base), center_pos)
    hidden = _hidden_cells(tri, layer.label) if layer.label is not None else np.zeros(len(tri), bool)
    out = [(base.texture, center_pos, verts[:, :3], tri, hidden)]
    if layer.near is not None:
        near_center = center(layer.near)
        near_verts, near_tri = _near_mesh(layer.near, place(layer.near), near_center)
        if len(near_tri):
            out.append((layer.near.texture, near_center, near_verts[:, :3], near_tri, np.zeros(len(near_tri), bool)))
    return out, verts, layer


def _render_layers(
    subject: Subject, center, place, place_eyes, size: int, supersample: int,
    feather: float, background: tuple[int, int, int], matte=None, colour=None, layered: bool = True,
) -> np.ndarray:
    meshes, verts, layer = eye_meshes(subject, center, place, place_eyes, matte, colour, layered)
    near = None
    if layer.near is not None and len(meshes) > 1:
        near_texture, _center_pos, near_pos, near_tri, _hidden = meshes[1]
        h, w = near_texture.shape[:2]
        near_verts = np.hstack([near_pos.astype(np.float32), _uv(h, w)])
        near = (near_texture, near_verts, near_tri)
    return _paint_equirect(layer.base.texture, verts, meshes[0][3], size, supersample, feather, background, near)


def render_eye(
    subject: Subject,
    view: View,
    eye_x: float,
    size: int,
    supersample: int = 2,
    feather: float = 0.02,
    background: tuple[int, int, int] = (0, 0, 0),
    layered: bool = True,
) -> np.ndarray:
    """One eye as a size x size RGB uint8 image over a plain `background`
    colour. The photo's own borders (where the subject is cut off) fade out
    over `feather`. The face keeps its estimated depth, so a closer nose
    shifts more than the eyes. Where a near part ends in front of a far one,
    the far surface is continued under it (see `occlusion_layers`) for both
    eyes alike."""
    eyes = (-abs(eye_x), abs(eye_x)) if eye_x else (0.0,)
    return _render_layers(
        subject,
        lambda s: center_points(s, view),
        lambda s: eye_points(s, view, eye_x),
        [lambda s, e=e: eye_points(s, view, e) for e in eyes],
        size, supersample, feather, background, layered=layered,
    )


def render_yaw_eye(
    subject: Subject,
    view: View,
    yaw_deg: float,
    size: int,
    supersample: int = 2,
    feather: float = 0.02,
    background: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Equirectangular eye of the centred mesh yawed by `yaw_deg` degrees.

    Depth stays the estimate, so a closer nose swings farther than the eyes.
    Positive yaw turns the face
    toward the viewer's left. `view.lon` is ignored; distance, latitude, scale
    and relief are kept. The photo's borders fade out over `feather`."""
    centered = replace(view, lon=0.0)
    anchor = _placed_anchor(view)

    def turned(s: Subject, yaw: float) -> np.ndarray:
        return yaw_about(center_points(s, centered), anchor, yaw)

    return _render_layers(
        subject,
        lambda s: center_points(s, centered),
        lambda s: turned(s, yaw_deg),
        [lambda s: turned(s, -abs(yaw_deg)), lambda s: turned(s, abs(yaw_deg))],
        size, supersample, feather, background,
    )


def _draw(
    texture: np.ndarray,
    verts: np.ndarray,
    tri: np.ndarray,
    n: int,
    feather: float,
    near: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Draw the base mesh into an RGBA buffer, then the near layer
    `(texture, verts, triangles)` over it with its matte. GL thread only."""
    h, w = texture.shape[:2]
    ctx = _context()
    made = []
    try:
        color = ctx.texture((n, n), 4)
        made.append(color)
        depth = ctx.depth_renderbuffer((n, n))
        made.append(depth)
        fbo = ctx.framebuffer([color], depth)
        made.append(fbo)
        fbo.use()
        ctx.viewport = (0, 0, n, n)
        ctx.clear(0.0, 0.0, 0.0, 0.0)
        ctx.enable(ctx.DEPTH_TEST | ctx.BLEND)
        ctx.depth_mask = True
        ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA, ctx.ONE, ctx.ONE_MINUS_SRC_ALPHA
        program = ctx.program(vertex_shader=_VERTEX, fragment_shader=_FRAGMENT)
        made.append(program)
        program["far"] = FAR
        program["feather"] = feather
        program["tex"] = 0
        for layer_texture, layer_verts, layer_tri in [(texture, verts, tri)] + ([near] if near is not None else []):
            if len(layer_tri) == 0:
                continue
            vbo = ctx.buffer(np.ascontiguousarray(layer_verts, np.float32).tobytes())
            made.append(vbo)
            tex = ctx.texture((w, h), 4, np.ascontiguousarray(layer_texture).tobytes())
            made.append(tex)
            tex.build_mipmaps()
            tex.filter = (ctx.LINEAR_MIPMAP_LINEAR, ctx.LINEAR)
            tex.use(0)
            ibo = ctx.buffer(np.ascontiguousarray(layer_tri, np.uint32).tobytes())
            made.append(ibo)
            vao = ctx.vertex_array(program, [(vbo, "3f 2f", "in_pos", "in_uv")], ibo)
            made.append(vao)
            vao.render()
        raw = np.frombuffer(fbo.read(components=4), np.uint8).reshape(n, n, 4)[::-1]
        return np.ascontiguousarray(raw)
    finally:
        ctx.depth_mask = True
        for obj in reversed(made):
            obj.release()


def _composite(rgba: np.ndarray, background: tuple[int, int, int]) -> np.ndarray:
    """Premultiplied float RGBA over a plain colour -> RGB uint8."""
    bg = np.asarray(background, np.float32)
    out = rgba[..., :3] + (1.0 - rgba[..., 3:] / 255.0) * bg
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _smooth_steps(image: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Soften the pixel staircase along depth steps. A step ends the near
    surface on the photo's pixel grid, without the photo's own antialiasing."""
    band = cv2.dilate(edge, np.ones((5, 5), np.uint8))
    weight = cv2.GaussianBlur(np.minimum(band.astype(np.float32) / 255 * 1.5, 1.0), (0, 0), STEP_SMOOTH)
    soft = cv2.GaussianBlur(image.astype(np.float32), (0, 0), STEP_SMOOTH)
    out = image * (1 - weight[..., None]) + soft * weight[..., None]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


PREVIEW_LONG_SIDE = 640
"""Longer side, in pixels, of the turned confirmation images."""
_SHADE_ALBEDO = (0.72, 0.72, 0.72)
_KEY_DIR = (-0.25, 0.55, -1.0)
_FILL_DIR = (0.55, 0.15, -0.75)
_PREVIEW_MARGIN = 1.15
_FOV_LIMIT = math.radians(85.0)
"""Half-angle cap. tan(89 deg) is so steep that a subject at 80 deg would
shrink to a speck in the middle of the frame."""


def _unit(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    v = np.asarray(vector, np.float64)
    v = v / np.linalg.norm(v)
    return float(v[0]), float(v[1]), float(v[2])


@dataclass(frozen=True)
class TurnedViews:
    """Perspective pictures of the centered mesh, turned left and right."""

    textured_left: np.ndarray
    textured_right: np.ndarray
    shade_left: np.ndarray
    shade_right: np.ndarray


def _placed_anchor(view: View) -> np.ndarray:
    """Where the head sits when `lon` is 0: on the view ray, `distance` metres out."""
    lat = math.radians(view.lat)
    return view.distance * np.array([0.0, math.sin(lat), math.cos(lat)], np.float64)


def _vertex_normals(pos: np.ndarray, tri: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Unit vertex normals. Triangles in `step` are left out of the average,
    so a depth cliff does not tilt the surface on either side."""
    face = pos[tri].astype(np.float64)
    face_n = np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0])
    acc = np.zeros((len(pos), 3), np.float64)
    keep = ~step
    if keep.any():
        idx = tri[keep]
        n = face_n[keep]
        for corner in range(3):
            np.add.at(acc, idx[:, corner], n)
    length = np.linalg.norm(acc, axis=1)
    missing = length < 1e-8
    if step.any() and missing.any():
        idx = tri[step]
        n = face_n[step]
        for corner in range(3):
            sel = missing[idx[:, corner]]
            if sel.any():
                np.add.at(acc, idx[sel, corner], n[sel])
        length = np.linalg.norm(acc, axis=1)
    nrm = acc / np.maximum(length, 1e-12)[:, None]
    nrm[length < 1e-8] = (0.0, 0.0, -1.0)
    return nrm.astype(np.float32)


def depth_shade(
    subject: Subject,
    background: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Smooth shade of the same photo-space surface the depth panel shows.

    Each pixel is the depth panel's pixel, lit by the surface normal instead of
    painted with the nearness colour. The light comes from above, as in the
    turned previews."""
    h, w = subject.points.shape[:2]
    canvas = np.empty((h, w, 3), np.uint8)
    canvas[:] = background
    visible = subject.texture[..., 3] > 4
    tri = _triangles(visible)
    if len(tri) == 0:
        return canvas
    pos = subject.points.reshape(-1, 3).astype(np.float32).copy()
    pos[:, 1] *= -1
    nrm = _vertex_normals(pos, tri, _steps(subject, tri))
    shown = visible.reshape(-1)
    if _facing_away(nrm, pos, shown):
        nrm *= -1
    key = np.asarray(_unit(_KEY_DIR), np.float32)
    fill = np.asarray(_unit(_FILL_DIR), np.float32)
    lambert = (
        0.34
        + 0.70 * np.maximum(nrm @ key, 0.0)
        + 0.25 * np.maximum(nrm @ fill, 0.0)
    )
    rgb = np.clip(np.asarray(_SHADE_ALBEDO, np.float32) * lambert[:, None] * 255.0, 0, 255)
    image = rgb.astype(np.uint8).reshape(h, w, 3)
    mask = subject.texture[..., 3] > 127
    canvas[mask] = image[mask]
    return canvas


def _facing_away(nrm: np.ndarray, pos: np.ndarray, visible: np.ndarray) -> bool:
    """True when these front-surface normals point away from the camera.

    A front surface at +z points toward the camera, so its normal · position
    is negative. Decided once, before the yaw, so both turns stay consistent."""
    vis = visible & (np.linalg.norm(nrm, axis=1) > 0.5)
    if not vis.any():
        return False
    facing = np.einsum("ij,ij->i", nrm[vis].astype(np.float64), pos[vis].astype(np.float64))
    return float(facing.mean()) > 0.0


def _centered_mesh(subject: Subject, view: View):
    """Grid mesh placed at the centre (`lon` ignored), with the estimated depth.

    Depth steps are repainted with the far side's colour, as in `render_eye`,
    but their normals stay the far surface's so the cliff does not shade the cheek."""
    h, w = subject.texture.shape[:2]
    centered = replace(view, lon=0.0)
    pos = center_points(subject, centered).astype(np.float32)
    uv = _uv(h, w)
    visible = (subject.texture[..., 3] > 4).reshape(-1)
    tri = _triangles(visible.reshape(h, w))
    if len(tri) == 0:
        return None
    mask = face_mask(subject.texture)
    step = _outside_face(_steps(subject, tri), tri, mask)
    nrm = _vertex_normals(pos, tri, step)
    edge = np.zeros(len(pos), np.float32)
    if step.any():
        sel = tri[step]
        far = _beyond(subject, sel)
        edge[sel.ravel()] = 1.0
        extra_pos = pos[sel.ravel()]
        extra_nrm = nrm[np.repeat(far, 3)]
        extra_uv = uv[np.repeat(far, 3)]
        extra_edge = np.ones(len(extra_pos), np.float32)
        extra_tri = len(pos) + np.arange(len(extra_pos), dtype=np.uint32).reshape(-1, 3)
        tri = np.concatenate([tri[~step], extra_tri])
        pos = np.concatenate([pos, extra_pos])
        nrm = np.concatenate([nrm, extra_nrm])
        uv = np.concatenate([uv, extra_uv])
        edge = np.concatenate([edge, extra_edge])
    if _facing_away(nrm[: h * w], pos[: h * w], visible):
        nrm *= -1
    return pos, nrm, uv, edge, tri, visible


def _fit_fov(
    point_sets: list[np.ndarray],
    visible: np.ndarray,
    min_z: float,
    margin: float = _PREVIEW_MARGIN,
):
    """One vertical field of view and width/height that frames every yaw.

    Measured from the optical axis, so a subject below eye level stays in frame
    and the left and right pictures share a camera. Points closer than `min_z`
    are left out of the fit: a few vertices pulled up to the camera would make
    the frame a tall sliver and the subject a speck. The 99th percentile does
    the same for a thin spike that is not that close."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for pts in point_sets:
        z = pts[:, 2]
        vis = visible & (z > min_z)
        if not np.any(vis):
            continue
        xs.append(np.arctan2(np.abs(pts[vis, 0]), z[vis]))
        ys.append(np.arctan2(np.abs(pts[vis, 1]), z[vis]))
    if not xs:
        hx = hy = math.radians(20.0)
    else:
        hx = float(np.percentile(np.concatenate(xs), 99))
        hy = float(np.percentile(np.concatenate(ys), 99))
    hx = min(max(hx, 1e-3) * margin, _FOV_LIMIT)
    hy = min(max(hy, 1e-3) * margin, _FOV_LIMIT)
    return 2.0 * hy, math.tan(hx) / math.tan(hy)


def _preview_size(aspect: float, long_side: int) -> tuple[int, int]:
    long_side = max(2, int(long_side))
    aspect = max(float(aspect), 1e-3)
    if aspect >= 1.0:
        return long_side, max(2, int(round(long_side / aspect)))
    return max(2, int(round(long_side * aspect))), long_side


def _draw_perspective(
    texture: np.ndarray,
    verts: np.ndarray,
    tri: np.ndarray,
    width: int,
    height: int,
    feather: float,
    fov_y: float,
    aspect: float,
):
    """Draw into width x height colour, shade and edge buffers. GL thread only."""
    h, w = texture.shape[:2]
    ctx = _context()
    made = []
    try:
        color = ctx.texture((width, height), 4)
        made.append(color)
        shade = ctx.texture((width, height), 4)
        made.append(shade)
        marks = ctx.texture((width, height), 4)
        made.append(marks)
        depth = ctx.depth_renderbuffer((width, height))
        made.append(depth)
        fbo = ctx.framebuffer([color, shade, marks], depth)
        made.append(fbo)
        fbo.use()
        ctx.viewport = (0, 0, width, height)
        ctx.clear(0.0, 0.0, 0.0, 0.0)
        ctx.enable(ctx.DEPTH_TEST | ctx.BLEND)
        ctx.depth_func = "<"
        ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA, ctx.ONE, ctx.ONE_MINUS_SRC_ALPHA
        program = ctx.program(vertex_shader=_PERSPECTIVE_VERTEX, fragment_shader=_PERSPECTIVE_FRAGMENT)
        made.append(program)
        program["far"] = FAR
        program["feather"] = feather
        program["fov_y"] = fov_y
        program["aspect"] = aspect
        program["tex"] = 0
        program["albedo"] = _SHADE_ALBEDO
        program["key_dir"] = _unit(_KEY_DIR)
        program["fill_dir"] = _unit(_FILL_DIR)
        vbo = ctx.buffer(np.ascontiguousarray(verts, np.float32).tobytes())
        made.append(vbo)
        ibo = ctx.buffer(np.ascontiguousarray(tri, np.uint32).tobytes())
        made.append(ibo)
        tex = ctx.texture((w, h), 4, np.ascontiguousarray(texture).tobytes())
        made.append(tex)
        tex.build_mipmaps()
        tex.filter = (ctx.LINEAR_MIPMAP_LINEAR, ctx.LINEAR)
        tex.use(0)
        vao = ctx.vertex_array(program, [(vbo, "3f 3f 2f 1f", "in_pos", "in_nrm", "in_uv", "in_edge")], ibo)
        made.append(vao)
        vao.render()
        raw = np.frombuffer(fbo.read(components=4), np.uint8).reshape(height, width, 4)[::-1]
        shaded = np.frombuffer(fbo.read(components=4, attachment=1), np.uint8).reshape(height, width, 4)[::-1]
        edge = np.frombuffer(fbo.read(components=1, attachment=2), np.uint8).reshape(height, width)[::-1]
        return np.ascontiguousarray(raw), np.ascontiguousarray(shaded), np.ascontiguousarray(edge)
    finally:
        for obj in reversed(made):
            obj.release()


def _blank_views(size: int, background: tuple[int, int, int]) -> TurnedViews:
    side = max(2, int(size))
    blank = np.empty((side, side, 3), np.uint8)
    blank[:] = background
    return TurnedViews(blank, blank.copy(), blank.copy(), blank.copy())


def render_turned(
    subject: Subject,
    view: View,
    yaw_deg: float,
    size: int = PREVIEW_LONG_SIDE,
    feather: float = 0.02,
    background: tuple[int, int, int] = (0, 0, 0),
) -> TurnedViews:
    """Left and right yaw of the centred mesh, as a photo and as a smooth shade.

    `yaw_deg` is how far each picture turns from the front. The head stays at
    the centre (`view.lon` is ignored) and keeps `view`'s distance, latitude,
    scale and relief. The back of the subject does not exist, so a large yaw
    shows a gap. `size` is the longer side of each picture."""
    mesh = _centered_mesh(subject, view)
    if mesh is None:
        return _blank_views(size, background)
    pos, nrm, uv, edge, tri, visible = mesh
    anchor = _placed_anchor(view)
    yaw = abs(float(yaw_deg))
    turns = (yaw_about(pos, anchor, yaw), yaw_about(pos, anchor, -yaw))
    normals = (yaw_about(nrm, np.zeros(3), yaw), yaw_about(nrm, np.zeros(3), -yaw))
    n = int(visible.shape[0])
    # Keep a nose that is a little closer than the head. Drop vertices that the
    # depth estimate pulled up against the camera; those blow out the frame.
    min_z = max(0.15, float(view.distance) * 0.25)
    fov_y, aspect = _fit_fov([turns[0][:n], turns[1][:n]], visible, min_z)
    width, height = _preview_size(aspect, size)
    pixel_aspect = width / height

    def draw(turned, turned_nrm):
        verts = np.hstack([turned.astype(np.float32), turned_nrm.astype(np.float32), uv, edge.reshape(-1, 1)])
        raw, shaded, mark = _gl_thread.submit(
            _draw_perspective, subject.texture, verts, tri, width, height, feather, fov_y, pixel_aspect
        ).result()
        return _composite(_smooth_steps(raw, mark), background), _composite(shaded, background)

    textured_left, shade_left = draw(turns[0], normals[0])
    textured_right, shade_right = draw(turns[1], normals[1])
    pictures = _crop_to_subject(
        [textured_left, textured_right, shade_left, shade_right], background
    )
    return TurnedViews(*pictures)


def _crop_to_subject(images: list[np.ndarray], background: tuple[int, int, int], margin: float = 0.08):
    """Trim the shared empty border so a tall frame does not dwarf the subject.

    One box for every picture, so the left and right views stay aligned."""
    bg = np.asarray(background, np.int16)
    y0, x0, y1, x1 = images[0].shape[0], images[0].shape[1], 0, 0
    found = False
    for image in images:
        mask = np.abs(image.astype(np.int16) - bg).max(axis=2) > 12
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            continue
        found = True
        y0, y1 = min(y0, int(ys.min())), max(y1, int(ys.max()))
        x0, x1 = min(x0, int(xs.min())), max(x1, int(xs.max()))
    if not found:
        return images
    pad_y = max(2, int((y1 - y0) * margin))
    pad_x = max(2, int((x1 - x0) * margin))
    y0 = max(0, y0 - pad_y)
    x0 = max(0, x0 - pad_x)
    y1 = min(images[0].shape[0], y1 + pad_y + 1)
    x1 = min(images[0].shape[1], x1 + pad_x + 1)
    return [image[y0:y1, x0:x1] for image in images]
