"""Project an equirectangular eye back through a rectilinear camera.

The VR180 eye is the inside of a sphere. These functions photograph that sphere
again with an ordinary lens, so the result can be set beside the input photo.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def look_basis(look_lat: float, look_lon: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward, right and up unit vectors for a camera aimed at `look_lat`/`look_lon`.

    Latitudes and longitudes are degrees. Forward is the direction the lens
    points, right is the viewer's right, up is the top of the picture."""
    lat, lon = math.radians(look_lat), math.radians(look_lon)
    forward = np.array([
        math.sin(lon) * math.cos(lat),
        math.sin(lat),
        math.cos(lon) * math.cos(lat),
    ], np.float64)
    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(world_up, forward)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    up /= np.linalg.norm(up)
    return forward, right, up


def rectilinear_directions(
    height: int,
    width: int,
    hfov: float,
    vfov: float,
    look_lat: float = 0.0,
    look_lon: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit rays for a rectilinear picture of `hfov` by `vfov` degrees.

    Row 0 looks up. Returns three arrays shaped `(height, width)`."""
    xs = np.linspace(-math.tan(math.radians(hfov) / 2), math.tan(math.radians(hfov) / 2), width)
    ys = np.linspace(math.tan(math.radians(vfov) / 2), -math.tan(math.radians(vfov) / 2), height)
    x, y = np.meshgrid(xs, ys)
    forward, right, up = look_basis(look_lat, look_lon)
    wx = x * right[0] + y * up[0] + forward[0]
    wy = x * right[1] + y * up[1] + forward[1]
    wz = x * right[2] + y * up[2] + forward[2]
    rad = np.sqrt(wx * wx + wy * wy + wz * wz)
    return wx / rad, wy / rad, wz / rad


def direction_lonlat(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude in degrees. Longitude is `atan2(x, z)`."""
    lon = np.degrees(np.arctan2(x, z))
    rad = np.sqrt(x * x + y * y + z * z)
    lat = np.degrees(np.arcsin(np.clip(y / np.maximum(rad, 1e-8), -1.0, 1.0)))
    return lon, lat


def sample_equirect(eye: np.ndarray, lon: np.ndarray, lat: np.ndarray, background: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Bilinear sample of one 180x180 equirectangular eye.

    `lon` and `lat` are degrees, the same convention as the renderer: longitude
    increases to the viewer's right, latitude increases upward, and both cover
    -90..90 across the eye. Directions outside that hemisphere become
    `background`."""
    height, width = eye.shape[:2]
    map_x = ((lon + 90.0) / 180.0 * width - 0.5).astype(np.float32)
    map_y = ((90.0 - lat) / 180.0 * height - 0.5).astype(np.float32)
    picture = cv2.remap(eye, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=background)
    inside = (lon >= -90.0) & (lon <= 90.0) & (lat >= -90.0) & (lat <= 90.0)
    picture[~inside] = background
    return picture


def project_rectilinear(
    eye: np.ndarray,
    hfov: float,
    vfov: float,
    height: int,
    width: int,
    look_lat: float = 0.0,
    look_lon: float = 0.0,
    background: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Photograph the equirectangular eye with a rectilinear lens.

    `hfov` and `vfov` are the lens angles in degrees. `look_lat` and `look_lon`
    are where the lens points, in degrees."""
    x, y, z = rectilinear_directions(height, width, hfov, vfov, look_lat, look_lon)
    lon, lat = direction_lonlat(x, y, z)
    return sample_equirect(eye, lon, lat, background)


def fisheye_equidistant(eye: np.ndarray, size: int = 720, background: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Equidistant fisheye of the eye: the rim of the circle is 90° from forward.

    This is the projection a VR180 fisheye lens records before the picture is
    unwrapped into an equirectangular square."""
    coords = np.arange(size, dtype=np.float64) + 0.5
    cx = size / 2
    dx = (coords[None, :] - cx) / cx
    dy = (cx - coords[:, None]) / cx
    radius = np.hypot(dx, dy)
    theta = np.clip(radius, 0, 1) * (math.pi / 2)
    phi = np.arctan2(dy, dx)
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    lon, lat = direction_lonlat(x, y, z)
    picture = sample_equirect(eye, lon, lat, background)
    picture[radius > 1] = background
    return picture
