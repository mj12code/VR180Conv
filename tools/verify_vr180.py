"""Verify a VR180 image by pasting both eyes onto the sphere and synthesizing
a binocular (left+right) fused view.

Checks both physical geometry and human binocular vision criteria:
1. Width ratios on the sphere when looking at the eyes, chest and waist
   compared against the input photo (AGENTS.md rule).
2. Vertical disparity between left and right spherical views (must stay near 0 deg).
3. Vergence-aligned left+right synthesis (anaglyph + epipolar-warped fusion) to
   detect binocular rivalry (one-eye artifacts, double edges, blur mismatch).
4. Half-occlusion horizontal-stripe detector (catches rubber-sheet single-pixel
   stretching like alternating horizontal bars next to an occluder).
5. Sharpness retention vs. the input photo (reprojected onto the input photo's
   pixels so localized over-blurring is immediately quantified).
6. Absolute size: the height of the face as the two eyes see it (its angle at
   the distance the disparity gives) against a person's. The width ratios
   above compare shapes only, and passed pictures whose head was twice life size.
7. Contours, whole subject and the areas of tools/vr180_rois.json, in each eye:
   the share drawn stretched or squeezed sideways against the centre view, and
   the pixels where the background shows through between the layers, and the
   pixels the layers changed far from any depth step or in the face's features.

`failures` in the report lists what is out of range; the limits are
`FACE_HEIGHT_M`, `ROI_STRETCH_PCT`, `SEE_THROUGH_PX`, `UNEXPLAINED_PX` and `FEATURE_CHANGE_PX`.

Usage:
    python -m tools.verify_vr180 --photo sample/sample.png --vr180 sample/sample_LR_180.jpg
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vr180conv import render  # noqa: E402
from vr180conv.flatten import project_rectilinear  # noqa: E402
from vr180conv.framing import place_subject  # noqa: E402
from vr180conv.measure import NoFaceError, detect_face, measure_sbs  # noqa: E402
from vr180conv.pipeline import BACKGROUNDS, IPD_M, ConvertParams, load_image, prepare  # noqa: E402
from vr180conv.scene import build_subject  # noqa: E402

LABELS = {"eyes": "eyes", "chest": "chest", "waist": "waist"}
VIEW_FOV = 50.0
BORDER_FEATHER = 0.02
"""`render.render_eye`'s default `feather`: share of the photo over which its border fades out."""
FACE_HEIGHT_M = (0.14, 0.24)
"""Height of the detected face box on a person. Real stereo photos
(measured on three real stereo photos) give 0.15-0.19 m."""
STRETCH_RANGE = (0.8, 1.25)
"""A part drawn narrower or wider than this, against the centre view, is squeezed or stretched..."""
STRETCH_MIN_PX = 1.0
"""...when it also changes by this many output pixels (at 4320x2160). A smaller change cannot be told from the photo's own pixels."""
OUTPUT_PX_PER_RAD = 2160 / math.pi
ROI_STRETCH_PCT = 2.0
"""Largest share, in percent, of a checked area that may be out of `STRETCH_RANGE` in one eye."""
ROIS_PATH = ROOT / "tools" / "vr180_rois.json"


def _use_jp(plt) -> None:
    from matplotlib import font_manager

    for path in (
        r"C:\Windows\Fonts\YuGothM.ttc",
        r"C:\Windows\Fonts\meiryo.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def _seen_width(lat: float, lon0: float, lon1: float) -> float:
    a = math.radians(lat)
    c = math.sin(a) ** 2 + math.cos(a) ** 2 * math.cos(math.radians(lon1 - lon0))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _span(row: np.ndarray) -> tuple[int, int] | None:
    cols = np.where(row)[0]
    return (int(cols[0]), int(cols[-1])) if cols.size else None


def _subject_mask(img: np.ndarray, background: tuple[int, int, int]) -> np.ndarray:
    diff = np.abs(img.astype(np.int16) - np.asarray(background)).max(axis=2)
    return (diff > 25) & (img.max(axis=2) >= 12)


def _auto_rows(shown: np.ndarray, face) -> dict[str, int]:
    """Choose photo rows for eyes, chest and waist inside the visible subject."""
    ys = np.nonzero(shown.any(axis=1))[0]
    y_top, y_bot = int(ys[0]), int(ys[-1])
    # The photo's own border fades out over `feather` (2% of its size) in the
    # render, so a row inside that fade measures the fade, not the body: a
    # one-pixel shift of the fade changed the width there by tens of percent.
    fade = int(math.ceil(BORDER_FEATHER * shown.shape[0])) + 4
    y_bot = min(y_bot, shown.shape[0] - 1 - fade)
    span = max(y_bot - y_top, 1)
    if face is not None:
        eyes_y = int(round((face.eye_l[1] + face.eye_r[1]) / 2.0))
        chest_y = int(round(face.y + face.h * 1.9))
        waist_y = int(round(face.y + face.h * 3.3))
    else:
        eyes_y = y_top + int(round(0.18 * span))
        chest_y = y_top + int(round(0.45 * span))
        waist_y = y_top + int(round(0.75 * span))
    eyes_y = int(np.clip(eyes_y, y_top + 4, y_bot - 4))
    chest_y = int(np.clip(chest_y, eyes_y + 10, y_bot - 4))
    waist_y = int(np.clip(waist_y, chest_y + 10, y_bot - 4))
    return {"eyes": eyes_y, "chest": chest_y, "waist": waist_y}


def _estimate_vergence_shift(
    left: np.ndarray, right: np.ndarray, fg_l: np.ndarray, fg_r: np.ndarray,
) -> tuple[float, float]:
    """Global (dx, dy) shift in pixels to align `right` onto `left` on the foreground.

    `dx > 0` means shifting `right` rightward brings it onto `left` (normal
    crossed disparity for a subject in front of infinity). `dy` measures
    undesired vertical disparity.
    """
    gl = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gr = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Use high-pass (Sobel magnitude / local mean subtracted) inside foreground
    # so flat background does not dominate phase correlation.
    gl_hp = (gl - cv2.GaussianBlur(gl, (0, 0), 5.0)) * fg_l.astype(np.float32)
    gr_hp = (gr - cv2.GaussianBlur(gr, (0, 0), 5.0)) * fg_r.astype(np.float32)
    (dx, dy), _resp = cv2.phaseCorrelate(gr_hp, gl_hp)
    return float(dx), float(dy)


def _shift_image(img: np.ndarray, dx: float, dy: float, background: tuple[int, int, int]) -> np.ndarray:
    m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], np.float32)
    return cv2.warpAffine(
        img, m, (img.shape[1], img.shape[0]),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=background,
    )


def _stereo_fusion_metrics(
    left: np.ndarray,
    right: np.ndarray,
    fov_deg: float,
    background: tuple[int, int, int],
) -> dict:
    """Fuse left and right spherical views via vergence + epipolar horizontal flow.

    Returns quantitative binocular consistency, vertical disparity, half-occlusion
    stripe score, and visual arrays (anaglyph, rivalry heatmap, half-occlusion mask).
    """
    h, w = left.shape[:2]
    fg_l = _subject_mask(left, background)
    fg_r = _subject_mask(right, background)
    dx, dy = _estimate_vergence_shift(left, right, fg_l, fg_r)
    deg_per_px = fov_deg / w

    # Vergence-aligned right eye (horizontal shift ONLY, so any vertical error stays visible!)
    right_verged = _shift_image(right, dx, 0.0, background)
    anaglyph = right_verged.copy()
    anaglyph[..., 0] = left[..., 0]

    # Dense optical flow between vergence-aligned views (captures local depth disparity)
    gl = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    gr = cv2.cvtColor(right_verged, cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_lr = dis.calc(gl, gr, None)
    flow_rl = dis.calc(gr, gl, None)

    # Enforce strict epipolar geometry (horizontal warp only: dy = 0)
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow_lr[..., 0]
    map_y = grid_y
    warped_r = cv2.remap(
        right_verged, map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=background,
    )
    # Left-right consistency check separates binocularly visible surfaces from half-occlusions
    back_x = cv2.remap(flow_rl[..., 0], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    lr_err = np.abs(flow_lr[..., 0] + back_x)
    valid_map = (map_x >= 0) & (map_x <= w - 1)
    warped_fg_r = cv2.remap(
        fg_r.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    ) > 0
    # Erode outer silhouette by 3 px so soft matting fringes do not count as rivalry
    fg_inner = cv2.erode(fg_l.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    bino = fg_inner & valid_map & warped_fg_r & (lr_err <= 2.0)
    half_occ = fg_inner & ~bino

    # Binocular rivalry = per-pixel RGB L1 error after horizontal epipolar warping
    diff = np.abs(left.astype(np.float32) - warped_r.astype(np.float32)).mean(axis=2)
    bino_mae = float(diff[bino].mean()) if bino.any() else 0.0
    bino_p95 = float(np.percentile(diff[bino], 95)) if bino.any() else 0.0
    rivalry_high_pct = float((diff[fg_inner] > 20.0).mean() * 100.0) if fg_inner.any() else 0.0

    # Residual vertical disparity inside binocularly visible foreground
    v_disp_px = float(np.median(np.abs(flow_lr[..., 1][bino]))) if bino.any() else abs(dy)

    # Horizontal-stripe (barcode) detector on half-occluded & high-rivalry strips:
    # Stretched 1-pixel horizontal bars have large |dI/dy| and tiny |dI/dx|.
    gl_f = gl.astype(np.float32)
    gx = np.abs(cv2.Sobel(gl_f, cv2.CV_32F, 1, 0, ksize=3)) / 4.0
    gy = np.abs(cv2.Sobel(gl_f, cv2.CV_32F, 0, 1, ksize=3)) / 4.0
    stripe_zone = half_occ | (fg_inner & (diff > 15.0))
    # Pixels with strong vertical jump (row-to-row color switching) yet flat horizontally
    barcode = stripe_zone & (gy > 12.0) & (gy > 2.5 * (gx + 1.0))
    barcode_px = int(barcode.sum())
    barcode_pct = float(barcode_px / max(int(fg_inner.sum()), 1) * 100.0)

    rivalry_vis = np.clip(diff / 40.0 * 255.0, 0, 255).astype(np.uint8)
    rivalry_vis[~fg_l] = 0
    rivalry_heat = cv2.cvtColor(cv2.applyColorMap(rivalry_vis, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    return {
        "vergence_dx_px": round(dx, 2),
        "vergence_deg": round(dx * deg_per_px, 2),
        "vertical_disparity_px": round(v_disp_px, 2),
        "vertical_disparity_deg": round(v_disp_px * deg_per_px, 3),
        "binocular_rivalry_mae": round(bino_mae, 2),
        "binocular_rivalry_p95": round(bino_p95, 2),
        "rivalry_gt20_pct": round(rivalry_high_pct, 2),
        "half_occ_pct": round(float(half_occ.sum() / max(int(fg_inner.sum()), 1) * 100.0), 2),
        "barcode_stripe_px": barcode_px,
        "barcode_stripe_pct": round(barcode_pct, 3),
        "_arrays": {
            "anaglyph": anaglyph,
            "rivalry_heat": rivalry_heat,
            "barcode_mask": barcode,
        },
    }


def _reproject_sharpness(
    photo: np.ndarray,
    eye: np.ndarray,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    shown: np.ndarray,
    roi_box: tuple[int, int, int, int] | None = None,
) -> dict:
    """Sample `eye` back onto the input photo's pixels and compare local sharpness."""
    size = eye.shape[0]
    map_x = ((lon_deg + 90.0) / 180.0 * size - 0.5).astype(np.float32)
    map_y = ((90.0 - lat_deg) / 180.0 * size - 0.5).astype(np.float32)
    back = cv2.remap(eye, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    inner = cv2.erode(shown.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    if roi_box is not None:
        y0, y1, x0, x1 = roi_box
        box_mask = np.zeros_like(inner)
        box_mask[y0:y1, x0:x1] = True
        inner = inner & box_mask

    g_in = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_out = cv2.cvtColor(back, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap_in = np.abs(cv2.Laplacian(g_in, cv2.CV_32F, ksize=3))
    lap_out = np.abs(cv2.Laplacian(g_out, cv2.CV_32F, ksize=3))
    e_in = float(lap_in[inner].mean()) if inner.any() else 0.0
    e_out = float(lap_out[inner].mean()) if inner.any() else 0.0
    mae = float(np.abs(photo.astype(np.float32) - back.astype(np.float32)).mean(axis=2)[inner].mean()) if inner.any() else 0.0
    return {
        "sharpness_retention": round(e_out / max(e_in, 1e-6), 3),
        "reproj_mae": round(mae, 2),
        "_back": back,
    }


def apparent_size(sbs: np.ndarray) -> dict:
    """The face's height in metres as the pair shows it: the angle it fills, at
    the distance its disparity gives. Read from the image alone."""
    m = measure_sbs(sbs)
    slant = m.vergence_distance_m / max(math.cos(math.radians(m.face_lat_deg)), 1e-3)
    return {
        "face_height_m": round(2.0 * slant * math.tan(math.radians(m.face_height_deg) / 2.0), 4),
        "face_distance_m": round(slant, 3),
        "face_height_deg": round(m.face_height_deg, 2),
    }


def load_rois(photo_path: Path) -> list[dict]:
    if not ROIS_PATH.exists():
        return []
    data = json.loads(ROIS_PATH.read_text(encoding="utf-8"))
    return data.get(Path(photo_path).stem, [])


def drawn_meshes(subject, view, eye_x: float, **hooks):
    """The layers one eye draws: `[(texture, centre positions, eye positions, triangles, hidden)]`."""
    eyes = (-abs(eye_x), abs(eye_x))
    meshes, _verts, _layer = render.eye_meshes(
        subject,
        lambda s: render.center_points(s, view),
        lambda s: render.eye_points(s, view, eye_x),
        [lambda s, e=e: render.eye_points(s, view, e) for e in eyes],
        **hooks,
    )
    return meshes


def stretch_share(meshes, box: tuple[int, int, int, int] | None = None) -> float:
    """Percent of the drawn, solid area whose triangles are narrower or wider
    in this eye than in the centre view by more than `STRETCH_RANGE` and
    `STRETCH_MIN_PX`.

    `box` = (x0, y0, x1, y1) keeps only triangles wholly inside those photo pixels."""
    total = bad_area = 0.0
    for texture, center, pos, tri, hidden in meshes:
        alpha = texture[..., 3]
        w = alpha.shape[1]
        keep = (alpha.ravel()[tri].min(axis=1) >= 204) & ~hidden
        if box is not None:
            x0, y0, x1, y1 = box
            xs, ys = tri % w, tri // w
            keep &= (xs.min(1) >= x0) & (xs.max(1) < x1) & (ys.min(1) >= y0) & (ys.max(1) < y1)
        t = tri[keep]
        if len(t) == 0:
            continue
        lon_c, lat_c = render._equirect_lonlat(center)
        lon_e, _ = render._equirect_lonlat(pos)
        width_c = np.ptp(lon_c[t], axis=1)
        width_e = np.ptp(lon_e[t], axis=1)
        ratio = width_e / np.maximum(width_c, 1e-9)
        area = width_e * np.ptp(lat_c[t], axis=1)
        bad = ((ratio < STRETCH_RANGE[0]) | (ratio > STRETCH_RANGE[1])) & (
            np.abs(width_e - width_c) * OUTPUT_PX_PER_RAD >= STRETCH_MIN_PX
        )
        total += float(area.sum())
        bad_area += float(area[bad].sum())
    return 100.0 * bad_area / max(total, 1e-12)


def contour_checks(subject, view, rois: list[dict], ipd: float = IPD_M, **hooks) -> dict:
    """Sideways stretch in each eye: over the whole subject, and in each area of
    `rois` (photo boxes); and the cracks between layers over the whole subject.
    The renderer has no screen-space fill to count."""
    h, w = subject.texture.shape[:2]
    out: dict = {"eyes": {}, "rois": []}
    meshes = {}
    for name, eye_x in (("left", -ipd / 2.0), ("right", ipd / 2.0)):
        meshes[name] = drawn_meshes(subject, view, eye_x, **hooks)
        out["eyes"][name] = {
            "stretched_pct": round(stretch_share(meshes[name]), 3),
            "see_through_px": see_through_added(subject, view, eye_x),
            "unexplained_px": unexplained_change(subject, view, eye_x),
            "feature_change_px": feature_change(subject, view, eye_x),
        }
    for roi in rois:
        fx, fy, fw, fh = roi["photo_box_frac"]
        box = (int(fx * w), int(fy * h), int((fx + fw) * w) + 1, int((fy + fh) * h) + 1)
        entry = {"note": roi.get("note", ""), "eye_marked": roi.get("eye")}
        for name, layers_ in meshes.items():
            entry[name] = {"stretched_pct": round(stretch_share(layers_, box), 3)}
        out["rois"].append(entry)
    return out


SEE_THROUGH_PX = 100
"""More see-through pixels than this, added by the layers, in one eye is a crack."""


def see_through_added(subject, view, eye_x: float, size: int = 1080) -> int:
    """Pixels inside the subject where the background shows through in this eye
    with the two layers and not with the subject drawn as one surface: a crack
    between layers. Each eye is drawn over two colours; where they differ the
    picture is not solid."""
    from scipy.ndimage import binary_fill_holes

    def hollow(layered: bool) -> np.ndarray:
        a = render.render_eye(subject, view, eye_x, size, background=(0, 255, 0), layered=layered).astype(np.float32)
        b = render.render_eye(subject, view, eye_x, size, background=(255, 0, 255), layered=layered).astype(np.float32)
        solid = 1.0 - np.abs(a - b).sum(-1) / 765.0
        body = binary_fill_holes(solid > 0.5)
        inside = cv2.erode(body.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return inside & (solid < 0.9)

    plain = cv2.dilate(hollow(False).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return int((hollow(True) & ~plain).sum())


UNCHANGED_LAB = 12.0
"""A pixel that differs from the one-surface drawing by more than this (CIE Lab) has changed."""
NEAR_STEP_PX = 12
"""Output pixels around a step within which the two layers may change the picture."""
UNEXPLAINED_PX = 50
"""More changed pixels than this away from every step, in one eye, is a regression."""


def unexplained_change(subject, view, eye_x: float, size: int = 1080) -> int:
    """Pixels the two layers changed far from any depth step.

    The subject is drawn as one surface and with the layers; where they
    differ by more than `UNCHANGED_LAB` and no step is within `NEAR_STEP_PX`
    output pixels, the layers changed a part of the picture they have no
    business with."""
    from vr180conv import layers

    split = layers.split_subject(subject.texture, subject.points, subject.fov[0])
    if split is None:
        return 0
    one = render.render_eye(subject, view, eye_x, size, layered=False)
    two = render.render_eye(subject, view, eye_x, size)
    diff = np.linalg.norm(_lab(two.reshape(-1, 3)) - _lab(one.reshape(-1, 3)), axis=1).reshape(size, size)
    lon, lat = render._equirect_lonlat(render.eye_points(subject, view, eye_x))
    c = split.cliffs
    near_step = (c.distance <= layers.REACH_PX).ravel() & (subject.texture[..., 3] > 4).ravel()
    xs = np.clip((np.degrees(lon[near_step]) + 90.0) / 180.0 * size, 0, size - 1).astype(int)
    ys = np.clip((90.0 - np.degrees(lat[near_step])) / 180.0 * size, 0, size - 1).astype(int)
    near = np.zeros((size, size), np.uint8)
    near[ys, xs] = 1
    near = cv2.dilate(near, np.ones((2 * NEAR_STEP_PX + 1, 2 * NEAR_STEP_PX + 1), np.uint8)) > 0
    return int(((diff > UNCHANGED_LAB) & ~near).sum())


FEATURE_CHANGE_PX = 5
"""More changed pixels than this inside the eyes, nose and lips, in one eye, is a regression."""


def feature_change(subject, view, eye_x: float, size: int = 1080) -> int:
    """Pixels of the face's eyes, nose and lips that the two layers changed.

    The features are drawn as the photo has them; layered there, the far eye
    behind the nose was invented and came out whited out. The hull is the one
    `layers.feature_mask` keeps unsplit, and the comparison is with the
    subject drawn as one surface."""
    from vr180conv import layers

    mask = layers.feature_mask(subject.texture[..., :3], subject.points[..., 2])
    if mask is None:
        return 0
    one = render.render_eye(subject, view, eye_x, size, layered=False)
    two = render.render_eye(subject, view, eye_x, size)
    diff = np.linalg.norm(_lab(two.reshape(-1, 3)) - _lab(one.reshape(-1, 3)), axis=1).reshape(size, size)
    lon, lat = render._equirect_lonlat(render.eye_points(subject, view, eye_x))
    inside = mask.ravel() & (subject.texture[..., 3] > 4).ravel()
    xs = np.clip((np.degrees(lon[inside]) + 90.0) / 180.0 * size, 0, size - 1).astype(int)
    ys = np.clip((90.0 - np.degrees(lat[inside])) / 180.0 * size, 0, size - 1).astype(int)
    footprint = np.zeros((size, size), np.uint8)
    footprint[ys, xs] = 1
    footprint = cv2.morphologyEx(footprint, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    footprint = cv2.erode(footprint.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return int(((diff > UNCHANGED_LAB) & footprint).sum())


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32).reshape(-1, 1, 3) / 255.0, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def failures(size: dict | None, contours: dict) -> list[str]:
    """What in a report is out of range."""
    found = []
    if size is not None and not FACE_HEIGHT_M[0] <= size["face_height_m"] <= FACE_HEIGHT_M[1]:
        found.append(f"size: face {100 * size['face_height_m']:.1f} cm")
    for eye, entry in contours["eyes"].items():
        if entry["see_through_px"] > SEE_THROUGH_PX:
            found.append(f"crack {eye}: {entry['see_through_px']} px")
        if entry["feature_change_px"] > FEATURE_CHANGE_PX:
            found.append(f"face features changed {eye}: {entry['feature_change_px']} px")
        if entry["unexplained_px"] > UNEXPLAINED_PX:
            found.append(f"change away from a step {eye}: {entry['unexplained_px']} px")
    for roi in contours["rois"]:
        for eye in ("left", "right"):
            pct = roi[eye]["stretched_pct"]
            if pct > ROI_STRETCH_PCT:
                found.append(f"stretch {eye} ({roi['note']}): {pct:.1f}%")
    return found


def verify(
    photo_path: Path,
    vr180_path: Path,
    background: tuple[int, int, int] = BACKGROUNDS["slate"],
    shot: int = 540,
    fov: float = VIEW_FOV,
    analysis=None,
    life_size: bool = True,
) -> dict:
    """`life_size=False` rebuilds the geometry of an output made before the
    face-size correction (fe4b210), for its width and contour checks."""
    if analysis is None:
        analysis = prepare(load_image(photo_path))
    subject = build_subject(analysis.image, analysis.alpha, analysis.geometry, life_size=life_size)
    placed = place_subject(subject)
    params = replace(
        ConvertParams(), distance=placed.distance, lat=placed.lat, lon=placed.lon, scale=placed.scale,
        gain=placed.gain, origin=placed.origin, approach=placed.approach, near=placed.near,
        photo_near=placed.photo_near,
    )
    view = params.view()
    face = detect_face(analysis.image)
    shown = subject.texture[..., 3] > 127
    h, w = shown.shape

    centre_pts = render.center_points(subject, view).reshape(h, w, 3)
    half_ipd = IPD_M / 2.0
    lon_l = np.degrees(np.arctan2(centre_pts[..., 0] + half_ipd, centre_pts[..., 2]))
    lon_r = np.degrees(np.arctan2(centre_pts[..., 0] - half_ipd, centre_pts[..., 2]))
    lat_placed = np.degrees(np.arcsin(np.clip(
        centre_pts[..., 1] / np.linalg.norm(centre_pts, axis=-1), -1.0, 1.0,
    )))

    sbs = np.asarray(Image.open(vr180_path).convert("RGB"))
    size = sbs.shape[0]
    eyes = {"left": sbs[:, :size], "right": sbs[:, size:]}
    lon_axis = (np.arange(size) + 0.5) / size * 180.0 - 90.0
    masks = {
        k: _subject_mask(img, background) & (np.abs(lon_axis) < 70.0)[None, :]
        for k, img in eyes.items()
    }

    rows = _auto_rows(shown, face)

    def out_row(lat: float) -> int:
        return int(round((90.0 - lat) / 180.0 * size - 0.5))

    def col_lon(col: float) -> float:
        return (col + 0.5) / size * 180.0 - 90.0

    def row_lat(y: int) -> float:
        band = slice(max(0, y - 2), min(h, y + 3))
        return float(np.median(lat_placed[band][shown[band]]))

    def row_lon(y: int) -> float:
        band = slice(max(0, y - 2), min(h, y + 3))
        return float(np.median(0.5 * (lon_l[band][shown[band]] + lon_r[band][shown[band]])))

    views_report = {}
    visuals = {}
    for key, y in rows.items():
        s_in = _span(shown[y])
        lat = row_lat(y)
        lon = row_lon(y)
        r = out_row(lat)
        entry = {"photo_row": y, "photo_px": (s_in[1] - s_in[0] + 1) if s_in else 0, "lat_deg": round(lat, 2), "lon_deg": round(lon, 2)}
        for side, m in masks.items():
            s = _span(m[max(0, r - 1):min(size, r + 2)].any(axis=0))
            if s is not None:
                lon0, lon1 = col_lon(s[0] - 0.5), col_lon(s[1] + 0.5)
                entry[side] = {"lon_deg": [round(lon0, 2), round(lon1, 2)], "seen_deg": round(_seen_width(lat, lon0, lon1), 2)}
            else:
                entry[side] = {"lon_deg": [0.0, 0.0], "seen_deg": 0.0}

        # Paste BOTH eyes onto the sphere and look at (lat, lon)
        sphere_l = project_rectilinear(eyes["left"], fov, fov, shot, shot, look_lat=lat, look_lon=lon, background=background)
        sphere_r = project_rectilinear(eyes["right"], fov, fov, shot, shot, look_lat=lat, look_lon=lon, background=background)
        stereo = _stereo_fusion_metrics(sphere_l, sphere_r, fov, background)
        vis_arrays = stereo.pop("_arrays")
        entry["stereo"] = stereo

        # Per-band sharpness retention vs input photo
        y0, y1 = max(0, y - h // 8), min(h, y + h // 8)
        sh_l = _reproject_sharpness(analysis.image, eyes["left"], lon_l, lat_placed, shown, (y0, y1, 0, w))
        sh_r = _reproject_sharpness(analysis.image, eyes["right"], lon_r, lat_placed, shown, (y0, y1, 0, w))
        entry["sharpness_left"] = sh_l["sharpness_retention"]
        entry["sharpness_right"] = sh_r["sharpness_retention"]
        entry["reproj_mae_left"] = sh_l["reproj_mae"]
        entry["reproj_mae_right"] = sh_r["reproj_mae"]

        views_report[key] = entry
        visuals[key] = {
            "left": sphere_l,
            "right": sphere_r,
            "anaglyph": vis_arrays["anaglyph"],
            "rivalry": vis_arrays["rivalry_heat"],
        }

    # Width ratios relative to eyes (AGENTS.md)
    base = views_report["eyes"]
    for entry in views_report.values():
        entry["photo_ratio"] = round(entry["photo_px"] / max(base["photo_px"], 1), 3)
        for side in ("left", "right"):
            b_deg = max(base[side]["seen_deg"], 1e-6)
            entry[side]["ratio"] = round(entry[side]["seen_deg"] / b_deg, 3)
            entry[side]["ratio_error_pct"] = round((entry[side]["ratio"] / max(entry["photo_ratio"], 1e-6) - 1.0) * 100.0, 1)

    global_sh_l = _reproject_sharpness(analysis.image, eyes["left"], lon_l, lat_placed, shown)
    global_sh_r = _reproject_sharpness(analysis.image, eyes["right"], lon_r, lat_placed, shown)

    try:
        size_report = apparent_size(sbs)
    except NoFaceError:
        size_report = None
    contours = contour_checks(subject, view, load_rois(photo_path))

    return {
        "size": size_report,
        "contours": contours,
        "failures": failures(size_report, contours),
        "photo": str(photo_path),
        "vr180": str(vr180_path),
        "global_sharpness_left": global_sh_l["sharpness_retention"],
        "global_sharpness_right": global_sh_r["sharpness_retention"],
        "global_reproj_mae_left": global_sh_l["reproj_mae"],
        "global_reproj_mae_right": global_sh_r["reproj_mae"],
        "views": views_report,
        "_visuals": visuals,
    }


def save_figure(report: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _use_jp(plt)
    visuals = report["_visuals"]
    views = report["views"]
    keys = ["eyes", "chest", "waist"]
    fig, axes = plt.subplots(len(keys), 4, figsize=(15, 11))
    col_titles = ["Sphere, left eye", "Sphere, right eye", "Both eyes (vergence-aligned anaglyph)", "Binocular mismatch heat map (|L - WarpedR|)"]
    for r_idx, key in enumerate(keys):
        v = visuals[key]
        e = views[key]
        st = e["stereo"]
        imgs = [v["left"], v["right"], v["anaglyph"], v["rivalry"]]
        for c_idx, im in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            ax.imshow(im)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=11, weight="bold")
            ax.axis("off")
        axes[r_idx, 0].text(
            6, 22,
            f"{LABELS[key]} (lat {e['lat_deg']:+.1f}°)\n"
            f"width ratio L:{e['left']['ratio']:.2f} / R:{e['right']['ratio']:.2f} (input {e['photo_ratio']:.2f})\n"
            f"sharpness ratio L:{e['sharpness_left']:.2f} / R:{e['sharpness_right']:.2f}",
            color="white", fontsize=9, weight="bold", va="top",
            bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none", "pad": 3},
        )
        axes[r_idx, 3].text(
            6, 22,
            f"vergence {st['vergence_deg']:+.2f}° / vertical offset {st['vertical_disparity_deg']:.2f}°\n"
            f"binocular MAE:{st['binocular_rivalry_mae']:.1f} (P95:{st['binocular_rivalry_p95']:.1f})\n"
            f"stripe detection: {st['barcode_stripe_px']} px ({st['barcode_stripe_pct']:.2f}%)",
            color="white", fontsize=9, weight="bold", va="top",
            bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none", "pad": 3},
        )
    fig.suptitle(
        f"VR180 sphere / both-eye check: {Path(report['vr180']).name}  "
        f"(overall sharpness ratio L:{report['global_sharpness_left']:.3f} / R:{report['global_sharpness_right']:.3f})",
        fontsize=13, weight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo", type=Path, required=True)
    ap.add_argument("--vr180", type=Path, required=True)
    ap.add_argument("--out-fig", type=Path, default=None, help="Save verification figure PNG/JPG here")
    ap.add_argument("--fov", type=float, default=VIEW_FOV)
    ap.add_argument("--raw-scale", action="store_true",
                    help="the output was made without the face-size correction (fe4b210)")
    args = ap.parse_args(argv)

    report = verify(args.photo.resolve(), args.vr180.resolve(), fov=args.fov, life_size=not args.raw_scale)
    if args.out_fig is not None:
        save_figure(report, args.out_fig)
        print(f"wrote {args.out_fig}")
    report.pop("_visuals")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
