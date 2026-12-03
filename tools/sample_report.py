"""Measure a VR180 output against its input photo and draw the figures of
docs/ja|en/VR180_parameters.md.

The output is put back on the sphere and looked at from the middle of each
eye at three rows of the photo: the eyes, the chest and the waist. The width
seen there is compared with the subject's width in the photo, and the
left/right shift there with the distance the subject was placed at.

    python -m tools.sample_report
    python -m tools.sample_report --photo sample/sample.png --vr180 outputs/sample_LR_180.jpg
    python -m tools.sample_report --lang all     # both languages: docs/images/ja and docs/images/en

The VR180 must be the default conversion of the photo (`cli.py <photo>`):
the placement is recomputed with the same defaults to know which output row
belongs to which photo row.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vr180conv import render  # noqa: E402
from vr180conv.flatten import look_basis, project_rectilinear  # noqa: E402
from vr180conv.framing import place_subject  # noqa: E402
from vr180conv.measure import detect_face  # noqa: E402
from vr180conv.pipeline import BACKGROUNDS, IPD_M, ConvertParams, load_image, prepare  # noqa: E402
from vr180conv.scene import build_subject  # noqa: E402
from tools import figlang  # noqa: E402

DATA = ROOT / "docs" / "data"
COLORS = {"eyes": "#e4572e", "chest": "#f3a712", "waist": "#29a3a3"}
VIEW_FOV = 60.0
"""Lens, in degrees, of the pictures taken from the middle of the sphere."""


STR = {
    "ja": {
        "row_eyes": "目", "row_chest": "胸", "row_waist": "腰",
        "pair_in": "入力 sample.png（{w}x{h}）",
        "pair_out": "出力 sample_LR_180.jpg（左目 | 右目、4320x2160）",
        "grid_lon": "経度（左右の角度、度）", "grid_lat": "緯度（上下の角度、度）",
        "grid_title": "左目（180°x180° の正距円筒）",
        "view_title": "{row}を見る（緯度 {lat:+.1f}°）\n見える幅 {seen:.1f}°、目との比 {ratio:.2f}（入力 {photo:.2f}）",
        "left_eye": "左目", "right_eye": "右目", "lon_label": "経度（度）",
        "disp_title": "顔の左右のずれ {px} px = {deg:.2f}°（白線は経度 0°）",
        "ipd": "目と目の間隔（IPD）63 mm",
        "verg_ylabel": "目からの前方の距離（m）",
        "verg_title": "上から見た図（横方向は 6 倍に拡大）",
        "verg_xlabel": "距離 D（m）", "verg_theta": "左右の目で見る方向の差 θ（度）",
    },
    "en": {
        "row_eyes": "Eyes", "row_chest": "Chest", "row_waist": "Waist",
        "pair_in": "Input sample.png ({w}x{h})",
        "pair_out": "Output sample_LR_180.jpg (left eye | right eye, 4320x2160)",
        "grid_lon": "Longitude (left-right angle, deg)", "grid_lat": "Latitude (up-down angle, deg)",
        "grid_title": "Left eye (180° x 180° equirectangular)",
        "view_title": "Looking at the {row} (latitude {lat:+.1f}°)\nWidth seen {seen:.1f}°\nRatio to the eyes {ratio:.2f} (input {photo:.2f})",
        "left_eye": "Left eye", "right_eye": "Right eye", "lon_label": "Longitude (deg)",
        "disp_title": "Left-right shift of the face: {px} px = {deg:.2f}° (white line: longitude 0°)",
        "ipd": "Eye spacing (IPD) 63 mm",
        "verg_ylabel": "Forward distance from the eyes (m)",
        "verg_title": "Seen from above (sideways scale x6)",
        "verg_xlabel": "Distance D (m)", "verg_theta": "Difference in direction seen by the two eyes θ (deg)",
    },
}
LANG = "ja"
"""Language of the figures being drawn (see `tools.figlang`)."""


def tr(key: str, **kw) -> str:
    return STR[LANG][key].format(**kw)


def row_label(key: str) -> str:
    return tr(f"row_{key}")


def _seen_width(lat: float, lon0: float, lon1: float) -> float:
    """Angle, in degrees, between two directions at one latitude.

    It is the width the eye sees when it looks at that latitude: a span of
    longitude shrinks with cos(latitude) on the sphere."""
    a = math.radians(lat)
    c = math.sin(a) ** 2 + math.cos(a) ** 2 * math.cos(math.radians(lon1 - lon0))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _span(row: np.ndarray) -> tuple[int, int] | None:
    cols = np.where(row)[0]
    return (int(cols[0]), int(cols[-1])) if cols.size else None


def _subject_mask(eye: np.ndarray, background: tuple[int, int, int]) -> np.ndarray:
    """Pixels of one equirect eye that are neither the background nor the black lens caps."""
    diff = np.abs(eye.astype(np.int16) - np.asarray(background)).max(axis=2)
    size = eye.shape[1]
    lon = (np.arange(size) + 0.5) / size * 180.0 - 90.0
    return (diff > 30) & (eye.max(axis=2) >= 12) & (np.abs(lon) < 70.0)[None, :]


def _disparity(left: np.ndarray, right: np.ndarray, row: int, col: int, half: int = 20) -> tuple[int, float]:
    """Shift in pixels (left x - right x) of the patch around (`col`, `row`) of the
    left eye, found along the same row of the right eye, and its match score.

    A small patch on one textured point (not a whole row) measures one depth:
    a row mixes parts at different distances, such as a belt and a skirt."""
    gl = left[row - half:row + half + 1].astype(np.float32).mean(axis=2)
    gr = right[row - half:row + half + 1].astype(np.float32).mean(axis=2)
    tmpl = gl[:, col - half:col + half + 1]
    tmpl = tmpl - tmpl.mean()
    best, best_score = 0, -1.0
    for shift in range(0, 200):
        cand = gr[:, col - shift - half:col - shift + half + 1]
        cand = cand - cand.mean()
        score = float((tmpl * cand).sum() / (np.linalg.norm(tmpl) * np.linalg.norm(cand) + 1e-9))
        if score > best_score:
            best, best_score = shift, score
    return best, best_score


def measure(photo: Path, vr180: Path, rows: dict[str, int], points: dict[str, int]) -> dict:
    """`rows[name]` is the photo row whose width is compared; `points[name]` is the
    column, on that row, of a textured point whose left/right shift is measured."""
    analysis = prepare(load_image(photo))
    subject = build_subject(analysis.image, analysis.alpha, analysis.geometry)
    placed = place_subject(subject)
    params = replace(
        ConvertParams(), distance=placed.distance, lat=placed.lat, lon=placed.lon, scale=placed.scale,
        gain=placed.gain, origin=placed.origin, approach=placed.approach, near=placed.near,
        photo_near=placed.photo_near,
    )
    view = params.view()
    face = detect_face(analysis.image)
    shown = subject.texture[..., 3] > 127
    pts = subject.points
    z = pts[..., 2]
    photo_lat = np.degrees(np.arcsin(np.clip(-pts[..., 1] / np.linalg.norm(pts, axis=-1), -1.0, 1.0)))
    h, w = shown.shape

    # Where every photo pixel ends up, seen from the middle of the eyes and from each eye.
    centre_pts = render.center_points(subject, view).reshape(h, w, 3)
    half_ipd = IPD_M / 2

    def lon_from(eye_x: float) -> np.ndarray:
        return np.degrees(np.arctan2(centre_pts[..., 0] - eye_x, centre_pts[..., 2]))

    lon_left, lon_right = lon_from(-half_ipd), lon_from(half_ipd)
    lat_placed = np.degrees(np.arcsin(np.clip(
        centre_pts[..., 1] / np.linalg.norm(centre_pts, axis=-1), -1.0, 1.0,
    )))

    sbs = np.asarray(Image.open(vr180).convert("RGB"))
    size = sbs.shape[0]
    eyes = {"left": sbs[:, :size], "right": sbs[:, size:]}
    masks = {name: _subject_mask(img, BACKGROUNDS["slate"]) for name, img in eyes.items()}

    def out_row(lat: float) -> int:
        return int(round((90.0 - lat) / 180.0 * size - 0.5))

    def col_lon(col: float) -> float:
        return (col + 0.5) / size * 180.0 - 90.0

    def row_lat(y: int) -> float:
        band = slice(max(0, y - 2), y + 3)
        return float(np.median(lat_placed[band][shown[band]]))

    head = np.zeros(shown.shape, bool)
    head[int(face.y):int(face.y + face.h), int(face.x):int(face.x + face.w)] = True
    head &= shown
    up = -pts[..., 1][head]
    face_height_m = float(np.subtract(*np.percentile(up, [98, 2])))
    face_forward_m = float(np.median(centre_pts[..., 2][head]))
    face_photo_deg = float(np.subtract(*np.percentile(photo_lat[head], [98, 2])))
    face_out_deg = float(np.subtract(*np.percentile(lat_placed[head], [98, 2])))
    nearest = shown & (z <= np.percentile(z[shown], 2))
    ny, nx = np.nonzero(nearest)

    in_rows = np.where(shown.any(axis=1))[0]
    summary = {
        "photo": str(photo.relative_to(ROOT)).replace("\\", "/"),
        "vr180": str(vr180.relative_to(ROOT)).replace("\\", "/"),
        "input_size": list(analysis.image.shape[1::-1]),
        "output_size": list(sbs.shape[1::-1]),
        "deg_per_px": 180.0 / size,
        "photo_fov_deg": [round(v, 1) for v in subject.fov],
        "photo_head_distance_m": round(float(subject.anchor[2]), 3),
        "photo_depth_range_m": [round(float(z[shown].min()), 2), round(float(z[shown].max()), 2)],
        "photo_nearest_m": round(float(np.percentile(z[shown], 2)), 3),
        "nearest_point_xy": [int(np.median(nx)), int(np.median(ny))],
        "subject_height_m": round(float(np.ptp(pts[..., 1][shown])), 3),
        "approach_m": round(placed.approach, 3),
        "near_m": placed.near,
        "gain": round(placed.gain, 3),
        "origin_deg": round(placed.origin, 2),
        "head_distance_m": round(placed.distance, 3),
        "head_lat_deg": round(placed.lat, 2),
        "head_lon_deg": round(placed.lon, 2),
        "throat_lat_deg": round(render.throat_latitude(subject, placed.gain, placed.origin), 2),
        "face_box": [round(v) for v in (face.x, face.y, face.w, face.h)],
        "face_height_m": round(face_height_m, 3),
        "face_forward_m": round(face_forward_m, 3),
        "face_life_deg": round(math.degrees(face_height_m / face_forward_m), 2),
        "face_photo_deg": round(face_photo_deg, 2),
        "face_vr180_deg": round(face_out_deg, 2),
        "top_row": {"mapped": out_row(row_lat(int(in_rows[0]) + 2)),
                    **{k: int(np.where(m.any(axis=1))[0][0]) for k, m in masks.items()}},
        "bottom_row": {"mapped": out_row(row_lat(int(in_rows[-1]) - 2)),
                       **{k: int(np.where(m.any(axis=1))[0][-1]) for k, m in masks.items()}},
    }

    results = {}
    for label, y in rows.items():
        s_in = _span(shown[y])
        lat = row_lat(y)
        r = out_row(lat)
        entry = {"photo_row": y, "photo_px": s_in[1] - s_in[0] + 1, "lat_deg": round(lat, 2), "vr180_row": r}
        for name, m in masks.items():
            s = _span(m[r - 1:r + 2].any(axis=0))
            lon0, lon1 = col_lon(s[0] - 0.5), col_lon(s[1] + 0.5)
            entry[name] = {"lon_deg": [round(lon0, 2), round(lon1, 2)], "seen_deg": round(_seen_width(lat, lon0, lon1), 2)}
        # The left/right shift at the row's marked point, and what its placed position predicts.
        x = points[label]
        col = int(round((lon_left[y, x] + 90.0) / 180.0 * size - 0.5))
        point_row = int(round((90.0 - lat_placed[y, x]) / 180.0 * size - 0.5))
        shift, score = _disparity(eyes["left"], eyes["right"], point_row, col)
        predicted = float(lon_left[y, x] - lon_right[y, x])
        forward = float(centre_pts[y, x, 2])
        measured_deg = shift * 180.0 / size
        entry["disparity_point"] = [x, y]
        entry["disparity_px"] = shift
        entry["disparity_deg"] = round(measured_deg, 2)
        entry["disparity_score"] = round(score, 3)
        entry["predicted_disparity_deg"] = round(predicted, 2)
        entry["distance_from_disparity_m"] = round(half_ipd / math.tan(math.radians(measured_deg) / 2), 3)
        entry["placed_forward_m"] = round(forward, 3)
        results[label] = entry
    base = results["eyes"]
    for entry in results.values():
        entry["photo_ratio"] = round(entry["photo_px"] / base["photo_px"], 3)
        for name in ("left", "right"):
            entry[name]["ratio"] = round(entry[name]["seen_deg"] / base[name]["seen_deg"], 3)
            entry[name]["ratio_error_pct"] = round((entry[name]["ratio"] / entry["photo_ratio"] - 1) * 100, 1)
    summary["rows"] = results
    summary["_arrays"] = {"photo": analysis.image, "eyes": eyes, "masks": masks}
    return summary


def draw(report: dict, lang: str = "ja") -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    global LANG
    LANG = lang
    figlang.use_font(plt, lang)
    images = figlang.images_dir(ROOT, lang)
    images.mkdir(parents=True, exist_ok=True)
    arrays = report["_arrays"]
    photo, eyes = arrays["photo"], arrays["eyes"]
    rows = report["rows"]
    size = eyes["left"].shape[0]
    out: list[Path] = []

    def save(fig, name):
        path = images / name
        fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        out.append(path)

    # 1. The pair, with the three rows on the photo.
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 3]})
    a.imshow(photo)
    for key, e in rows.items():
        a.axhline(e["photo_row"], color=COLORS[key], lw=2)
        a.text(8, e["photo_row"] - 14, row_label(key), color=COLORS[key], fontsize=12, weight="bold")
    a.set_title(tr("pair_in", w=photo.shape[1], h=photo.shape[0]))
    a.axis("off")
    b.imshow(np.hstack([eyes["left"], eyes["right"]])[::4, ::4])
    b.set_title(tr("pair_out"))
    b.axis("off")
    save(fig, "sample_pair.jpg")

    # 2. The left eye with its angle grid.
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.imshow(eyes["left"], extent=(-90, 90, -90, 90))
    for v in range(-75, 90, 15):
        ax.axvline(v, color="white", lw=0.6, alpha=0.6)
        ax.axhline(v, color="white", lw=0.6, alpha=0.6)
    for key, e in rows.items():
        ax.axhline(e["lat_deg"], color=COLORS[key], lw=1.6)
        ax.text(50, e["lat_deg"] + 2.5, f"{row_label(key)} {e['lat_deg']:+.1f}°", color=COLORS[key], fontsize=11,
                weight="bold", va="bottom", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_xticks(range(-90, 91, 30))
    ax.set_yticks(range(-90, 91, 30))
    ax.set_xlabel(tr("grid_lon"))
    ax.set_ylabel(tr("grid_lat"))
    ax.set_title(tr("grid_title"))
    save(fig, "sample_equirect_grid.png")

    # 3. The sphere photographed from its centre, looking at each row.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    shot = 540
    for ax, (key, e) in zip(axes, rows.items()):
        view = project_rectilinear(eyes["left"], VIEW_FOV, VIEW_FOV, shot, shot, look_lat=e["lat_deg"])
        ax.imshow(view)
        # The row's latitude through this lens, between the subject's two ends.
        lat = math.radians(e["lat_deg"])
        lons = np.radians(np.linspace(*e["left"]["lon_deg"], 50))
        dirs = np.stack([np.cos(lat) * np.sin(lons), np.full_like(lons, np.sin(lat)), np.cos(lat) * np.cos(lons)], 1)
        fwd, right, up = look_basis(e["lat_deg"], 0.0)
        half = math.tan(math.radians(VIEW_FOV) / 2)
        xs = (dirs @ right / (dirs @ fwd) / half + 1) / 2 * (shot - 1)
        ys = (1 - dirs @ up / (dirs @ fwd) / half) / 2 * (shot - 1)
        ax.plot(xs, ys, color=COLORS[key], lw=2.5)
        ax.set_title(
            tr("view_title", row=row_label(key).lower(), lat=e["lat_deg"], seen=e["left"]["seen_deg"],
               ratio=e["left"]["ratio"], photo=e["photo_ratio"]),
            fontsize=11,
        )
        ax.axis("off")
    save(fig, "sample_sphere_views.jpg")

    # 4. The face in the left and right eye: the same longitudes, the face shifted.
    e = rows["eyes"]
    r = e["vr180_row"]
    lon0, lon1 = e["left"]["lon_deg"]
    c0 = int((lon0 + 90) / 180 * size) - 60
    c1 = int((lon1 + 90) / 180 * size) + 60
    top, bottom = r - 170, r + 230
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, name in zip(axes, ("left", "right")):
        ax.imshow(eyes[name][top:bottom, c0:c1], extent=(
            (c0 + 0.5) / size * 180 - 90, (c1 + 0.5) / size * 180 - 90,
            90 - (bottom + 0.5) / size * 180, 90 - (top + 0.5) / size * 180,
        ))
        ax.axvline(0, color="white", lw=1)
        ax.set_title(tr("left_eye") if name == "left" else tr("right_eye"))
        ax.set_xlabel(tr("lon_label"))
    fig.suptitle(tr("disp_title", px=e["disparity_px"], deg=e["disparity_deg"]))
    save(fig, "sample_disparity.jpg")

    # 5. Distance and the angle between the two eyes' rays, with the three rows.
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2))
    half_ipd = IPD_M / 2
    # Labels stacked in order of distance, so rows at almost the same distance stay readable.
    order = sorted(rows.items(), key=lambda kv: kv[1]["distance_from_disparity_m"])
    for i, (key, e) in enumerate(order):
        d = e["distance_from_disparity_m"]
        a.plot([-half_ipd * 6, 0, half_ipd * 6], [0, d, 0], color=COLORS[key], lw=2)
        a.plot(0, d, "o", color=COLORS[key])
        label_y = 0.45 + 0.09 * i
        a.annotate(f"{row_label(key)}: {d:.2f} m → {e['disparity_deg']:.2f}°", (0, d), (0.24, label_y),
                   color=COLORS[key], fontsize=11, va="center",
                   arrowprops={"arrowstyle": "-", "color": COLORS[key], "lw": 0.8})
    a.plot([-half_ipd * 6, half_ipd * 6], [0, 0], "ks", ms=9)
    a.text(0, -0.035, tr("ipd"), ha="center", va="top")
    a.set_xlim(-0.3, 0.75)
    a.set_ylim(-0.1, 1.1)
    a.set_ylabel(tr("verg_ylabel"))
    a.set_xticks([])
    a.set_title(tr("verg_title"))
    dist = np.linspace(0.25, 3.0, 300)
    b.plot(dist, np.degrees(2 * np.arctan(half_ipd / dist)), "k")
    for i, (key, e) in enumerate(order):
        b.plot(e["distance_from_disparity_m"], e["disparity_deg"], "o", color=COLORS[key])
        b.annotate(row_label(key), (e["distance_from_disparity_m"], e["disparity_deg"]), (1.2 + 0.25 * i, 7.5 - 1.0 * i),
                   color=COLORS[key], fontsize=11, arrowprops={"arrowstyle": "-", "color": COLORS[key], "lw": 0.8})
    b.set_xlabel(tr("verg_xlabel"))
    b.set_ylabel(tr("verg_theta"))
    b.set_title("θ = 2·atan(IPD / 2D)")
    b.grid(alpha=0.3)
    save(fig, "sample_vergence.png")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo", type=Path, default=ROOT / "sample" / "sample.png")
    ap.add_argument("--vr180", type=Path, default=ROOT / "outputs" / "sample_LR_180.jpg")
    ap.add_argument("--marks", default="eyes=610:271,chest=560:900,waist=600:1225",
                    help="name=x:y for eyes, chest and waist: y is the photo row whose width is compared, "
                         "x a textured point on it (between the eyes, the bust, the belt buckle) "
                         "whose left/right shift is measured")
    ap.add_argument("--json", type=Path, default=DATA / "sample_measure.json")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--lang", choices=[*figlang.LANGS, "all"], default="ja",
                    help="language of the text in the figures (default: ja; the numbers are the same)")
    args = ap.parse_args(argv)
    marks = {k: tuple(int(n) for n in v.split(":")) for k, v in (part.split("=") for part in args.marks.split(","))}
    rows = {k: y for k, (_x, y) in marks.items()}
    points = {k: x for k, (x, _y) in marks.items()}
    report = measure(args.photo.resolve(), args.vr180.resolve(), rows, points)
    if not args.no_figures:
        for lang in figlang.languages(args.lang):
            for path in draw(report, lang):
                print(f"wrote {path.relative_to(ROOT)}")
    report.pop("_arrays")
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
