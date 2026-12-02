"""Photograph a converted VR180 eye again with the input photo's lens.

The equirectangular eye is the inside of a sphere. This replays that sphere
through a rectilinear camera, once aimed at the face and once at the hips,
and writes the pictures next to the original photo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vr180conv import render
from vr180conv.flatten import project_rectilinear, sample_equirect
from vr180conv.pipeline import analyze, load_image
from vr180conv.scene import build_subject

BACKGROUND = (32, 36, 44)


def _subject_width(image: np.ndarray, background: tuple[int, int, int] = BACKGROUND) -> int:
    """Width, in pixels, of whatever is not the background on the middle rows."""
    height, width = image.shape[:2]
    y0, y1 = max(0, height // 2 - 2), min(height, height // 2 + 3)
    diff = np.abs(image[y0:y1].astype(np.int16) - np.asarray(background)).max(axis=2) > 18
    cols = np.where(diff.any(axis=0))[0]
    return int(cols[-1] - cols[0]) if cols.size else 0


def _band_lat(subject, view, lo: float, hi: float) -> float:
    placed = render.center_points(subject, view).reshape(subject.texture.shape[:2] + (3,))
    shown = subject.texture[..., 3] > 127
    rows = np.where(shown.any(1))[0]
    if rows.size == 0:
        return 0.0
    y0 = int(rows[0] + lo * (rows[-1] - rows[0]))
    y1 = int(rows[0] + hi * (rows[-1] - rows[0]))
    sel = np.zeros(shown.shape, bool)
    sel[y0:y1 + 1] = True
    sel &= shown
    pts = placed[sel]
    rad = np.linalg.norm(pts, axis=1)
    lat = np.degrees(np.arcsin(np.clip(pts[:, 1] / np.maximum(rad, 1e-9), -1, 1)))
    return float(np.median(lat))


def _photo_again(eye: np.ndarray, subject, view: render.View) -> np.ndarray:
    """Sample the sphere back through the input photo's own rays.

    Each pixel keeps the colour the centre eye stored for that photo ray, so
    this is the input picture with the background removed. A wide rectilinear
    lens is not used: at the widened field of view its edges stretch."""
    pre_lat = view.origin + view.lat / view.gain
    pre_lon = view.lon / render._longitude_factor(
        np.radians(pre_lat), view.gain, np.radians(view.origin),
    )
    placed = render.center_points(subject, render.View(
        view.distance, pre_lat, pre_lon, view.scale, view.relief, 1.0, 0.0, view.approach,
    ))
    rad = np.linalg.norm(placed, axis=1)
    photo_lat = np.arcsin(np.clip(placed[:, 1] / np.maximum(rad, 1e-8), -1.0, 1.0))
    photo_lon = np.arctan2(placed[:, 0], placed[:, 2])
    origin = np.radians(view.origin)
    lat = np.degrees(render._placed_latitude(photo_lat, view.gain, origin))
    lon = np.degrees(photo_lon * render._longitude_factor(photo_lat, view.gain, origin))
    h, w = subject.texture.shape[:2]
    return sample_equirect(eye, lon.reshape(h, w), lat.reshape(h, w), BACKGROUND)


def replay(photo: Path, out_dir: Path, eye_size: int = 720, shot: int = 640) -> dict:
    """Render the centre view and photograph the sphere at the face and the hips.

    Both photographs use the same 50° lens, so a change in width is the
    sphere's doing and not a change of lens."""
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis = analyze(load_image(photo))
    subject = build_subject(analysis.image, analysis.alpha, analysis.geometry)
    distance, lat, lon, scale, gain, origin, approach = render.frame_body(subject)
    view = render.View(
        distance=distance, lat=lat, lon=lon, scale=scale, relief=1.0, gain=gain, origin=origin, approach=approach,
    )
    eye = render.render_eye(
        subject, view, 0.0, eye_size, supersample=1, background=BACKGROUND,
    )
    face_lat = _band_lat(subject, view, 0.12, 0.28)
    hip_lat = _band_lat(subject, view, 0.72, 0.90)
    lens = 50.0
    face = project_rectilinear(eye, lens, lens, shot, shot, look_lat=face_lat, background=BACKGROUND)
    hips = project_rectilinear(eye, lens, lens, shot, shot, look_lat=hip_lat, background=BACKGROUND)
    stem = photo.stem
    Image.fromarray(eye).save(out_dir / f"{stem}_center_equirect.jpg", quality=90)
    Image.fromarray(face).save(out_dir / f"{stem}_replay_face.jpg", quality=90)
    Image.fromarray(hips).save(out_dir / f"{stem}_replay_hips.jpg", quality=90)
    photo_rgb = analysis.image
    ph, pw = photo_rgb.shape[:2]
    fitted = np.asarray(Image.fromarray(photo_rgb).resize((shot, max(1, round(shot * ph / pw)))))
    canvas_h = max(fitted.shape[0], shot)
    def _pad(image):
        canvas = np.empty((canvas_h, shot, 3), np.uint8)
        canvas[:] = BACKGROUND
        y0 = (canvas_h - image.shape[0]) // 2
        canvas[y0:y0 + image.shape[0]] = image
        return canvas
    strip = np.hstack([_pad(fitted), _pad(face), _pad(hips)])
    Image.fromarray(strip).save(out_dir / f"{stem}_replay_strip.jpg", quality=90)
    face_w, hip_w = _subject_width(face), _subject_width(hips)
    again = _photo_again(eye, subject, view)
    again_fit = np.asarray(Image.fromarray(again).resize((shot, max(1, round(shot * photo_rgb.shape[0] / photo_rgb.shape[1])))))
    Image.fromarray(np.hstack([_pad(fitted), _pad(again_fit)])).save(out_dir / f"{stem}_vs_input.jpg", quality=90)
    return {
        "photo": photo.name,
        "fov": tuple(round(v, 1) for v in subject.fov),
        "gain": round(gain, 2),
        "origin": round(origin, 2),
        "head_lat": round(lat, 1),
        "face_lat": round(face_lat, 1),
        "hip_lat": round(hip_lat, 1),
        "face_width_px": face_w,
        "hip_width_px": hip_w,
        "width_ratio": round(face_w / hip_w, 3) if hip_w else None,
        "eye": out_dir / f"{stem}_center_equirect.jpg",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("photo", type=Path)
    ap.add_argument("-o", "--output-dir", type=Path, default=ROOT / "outputs" / "replay")
    args = ap.parse_args(argv)
    info = replay(args.photo, args.output_dir)
    print(
        f"{info['photo']}: fov {info['fov']}, gain {info['gain']}, origin {info['origin']}°, "
        f"head lat {info['head_lat']}°, face lat {info['face_lat']}°, hip lat {info['hip_lat']}°, "
        f"middle width face {info['face_width_px']}px / hips {info['hip_width_px']}px"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
