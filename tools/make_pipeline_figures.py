"""Write the pictures used by docs/ja|en/VR180_capture_and_pipeline.md.

Every picture comes from sample/sample.png and its default conversion
outputs/sample_LR_180.jpg (make it first with `cli.py sample/sample.png`).
The diagrams use the positions the converter computes for a few marked
points of that photo, so their numbers are the real ones.

    python -m tools.make_pipeline_figures [--lang ja|en|all]

Japanese figures go to docs/images/ja, English ones to docs/images/en.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Wedge  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vr180conv import render  # noqa: E402
from vr180conv.flatten import fisheye_equidistant, sample_equirect  # noqa: E402
from vr180conv.framing import place_subject  # noqa: E402
from vr180conv.measure import detect_face  # noqa: E402
from vr180conv.pipeline import BACKGROUNDS, IPD_M, ConvertParams, load_image, prepare  # noqa: E402
from vr180conv.scene import build_subject  # noqa: E402
from tools import figlang  # noqa: E402

LANG = "ja"
"""Language of the figures being drawn (see `tools.figlang`)."""
OUT = figlang.images_dir(ROOT, LANG)
PHOTO = ROOT / "sample" / "sample.png"
VR180 = ROOT / "outputs" / "sample_LR_180.jpg"
SLATE = np.asarray(BACKGROUNDS["slate"])
INK = "#243044"
MUTED = "#5c6b7a"
RAY = "#9fb6c8"
BAD = "#c23b3b"
TEXT = 15
"""Base font size of every diagram, in points."""
DOT = 160
"""Marker area of a marked point, in points squared."""


STR = {
    "ja": {
        "pt_brow": "眉間", "pt_throat": "喉", "pt_chest": "胸", "pt_buckle": "バックル", "pt_skirt": "スカートの下端",
        "left_lens": "左のレンズ", "right_lens": "右のレンズ",
        "subject_top": "人物（上から見たところ）",
        "lens_gap": "間隔は目と同じくらい（約 6 cm）",
        "lens_sees": "それぞれ前の\n半球（180°）を写す",
        "cap_title1": "① 二つの魚眼レンズで撮る",
        "cap_title2": "② 片目の魚眼の円\n中心が正面、縁が正面から 90°",
        "lon_label": "経度（度）", "lat_label": "緯度（度）",
        "cap_title3": "③ 正方形に広げる（正距円筒）\n横が経度、縦が緯度、180°x180°",
        "in_title1": "① 入力 sample.png", "in_title2": "② 人物を切り抜く",
        "in_title3": "② カメラからの前方の距離（MoGe-3）", "in_bar": "m（黄色ほど近い）",
        "forward_label": "前方の距離（m）", "height_label": "高さ（m）",
        "move_title": "③ 全部の点を、写真の光線に沿って {cm:.1f} cm 近づける（横から見た図）",
        "legend_mark_photo": "印の点：写真のときの位置", "legend_mark_moved": "印の点：近づけた位置",
        "legend_body_photo": "人物：写真のときの位置", "legend_body_moved": "人物：近づけた位置",
        "camera": "撮影カメラ\n= 目の真ん中",
        "nearest": "いちばん近い点を\n{near:.2f} m に",
        "widen_a": "④a 広げる前（写真の角度のまま）",
        "widen_b": "④b 喉を目の高さにして、角度を {gain:.3f} 倍に広げた後",
        "floor": "赤の点線 {deg:.0f}°：足がこれより下なら全体を上げる",
        "widen_note": "緯度 = (写真の緯度 − {origin:.2f}°) × {gain:.3f}。{origin:.2f}° は写真での喉の高さ。点は前方の距離を変えずに上下へ動く。",
        "width_plain": "横も {gain:.3f} 倍しただけ", "width_more": "横は 1/cos(緯度) の分だけ多く広げる",
        "width_seen": "見える幅 {w:.2f}",
        "width_note": "見える幅は、記録した経度の幅 × cos(緯度)。1.00 は、写真の幅を同じ倍率で広げた幅。",
        "left_eye": "左目", "right_eye": "右目",
        "eyes_pair": "{name}：前方 {z:.2f} m → 左右の差 {diff:.2f}°",
        "eyes_note": "真上から見た図。目の間隔は 6 倍に広げ、点は正面にそろえて描いた。\n数字は実際の値",
        "eyes_title": "⑤ 左目と右目は、それぞれの位置から点を見る",
        "eye": "目", "fwd_len": "前方の距離 {v:.2f} m", "slant_len": "斜めの距離\n{v:.2f} m",
        "fwd_point": "{name}\n緯度 {lat:+.1f}°",
        "fwd_title": "横から見た図。目からの長さは 2 種類", "fwd_bar1": "前方の距離で割る（この変換）",
        "fwd_bar2": "斜めの距離で割った場合", "fwd_diff": "左右の目で見る方向の差",
        "fwd_note": "VR180 カメラのレンズは左右に並んでいるので、下にある物も前方の距離に応じてずれて写る。斜めの距離で割ると、ずれが小さくなり、遠くに見える。",
        "eq_title": "⑥ sample_LR_180.jpg の{eye}（一部を拡大）",
        "eq_point": "{name} {lat:+.1f}°, {lon:+.1f}°",
        "back_in": "入力 sample.png（切り抜き）",
        "back_out": "sample_LR_180.jpg の左目を、\n入力の各画素の方向で読み戻したもの",
        "missing": "{path} がありません。先に cli.py sample/sample.png を実行してください。",
    },
    "en": {
        "pt_brow": "Brow", "pt_throat": "Throat", "pt_chest": "Chest", "pt_buckle": "Buckle", "pt_skirt": "Skirt hem",
        "left_lens": "Left lens", "right_lens": "Right lens",
        "subject_top": "Subject (seen from above)",
        "lens_gap": "Spacing similar to the eyes (about 6 cm)",
        "lens_sees": "Each records the\nfront half (180°)",
        "cap_title1": "① Shot through two fisheye lenses",
        "cap_title2": "② One eye's fisheye circle\nCentre: straight ahead; rim: 90° off",
        "lon_label": "Longitude (deg)", "lat_label": "Latitude (deg)",
        "cap_title3": "③ Unfolded into a square\n(equirectangular, 180° x 180°)\nLongitude across, latitude down",
        "in_title1": "① Input sample.png", "in_title2": "② Subject cut out",
        "in_title3": "② Forward distance from the camera (MoGe-3)", "in_bar": "m (yellower = nearer)",
        "forward_label": "Forward distance (m)", "height_label": "Height (m)",
        "move_title": "③ Move every point {cm:.1f} cm closer along its photo ray (side view)",
        "legend_mark_photo": "Marked point: position in the photo", "legend_mark_moved": "Marked point: moved position",
        "legend_body_photo": "Subject: position in the photo", "legend_body_moved": "Subject: moved position",
        "camera": "Photo camera =\nmiddle of the eyes",
        "nearest": "Nearest point\nat {near:.2f} m",
        "widen_a": "④a Before widening (photo angles as shot)",
        "widen_b": "④b Throat at eye level, angles widened {gain:.3f}x",
        "floor": "Red dashed line {deg:.0f}°: if the feet fall\nbelow it, the whole picture is raised",
        "widen_note": "Latitude = (photo latitude − {origin:.2f}°) × {gain:.3f}. {origin:.2f}° is the throat's height in the photo. Points move up and down without changing their forward distance.",
        "width_plain": "Longitude widened only {gain:.3f}x", "width_more": "Longitude widened a further 1/cos(latitude)",
        "width_seen": "Width seen {w:.2f}",
        "width_note": "Width seen = recorded longitude span × cos(latitude). 1.00 is the photo's width scaled by the same factor.",
        "left_eye": "Left eye", "right_eye": "Right eye",
        "eyes_pair": "{name}: {z:.2f} m ahead → {diff:.2f}° apart",
        "eyes_note": "Seen from directly above. The eye spacing is\ndrawn 6x wider and the points are lined up\nstraight ahead. The numbers are the real values",
        "eyes_title": "⑤ Each eye sees the points from its own position",
        "eye": "Eye", "fwd_len": "Forward distance {v:.2f} m", "slant_len": "Slant distance\n{v:.2f} m",
        "fwd_point": "{name}\nLatitude {lat:+.1f}°",
        "fwd_title": "Side view. Two kinds of length from the eye", "fwd_bar1": "Using the forward distance (this conversion)",
        "fwd_bar2": "Using the slant distance instead", "fwd_diff": "Left-right difference in direction",
        "fwd_note": "A VR180 camera's lenses sit side by side, so an object below the axis also shifts by its forward distance.\nUsing the slant distance shrinks the shift and makes it look farther away.",
        "eq_title": "⑥ {eye} of sample_LR_180.jpg (zoomed in)",
        "eq_point": "{name} {lat:+.1f}°, {lon:+.1f}°",
        "back_in": "Input sample.png (cut out)",
        "back_out": "Left eye of sample_LR_180.jpg,\nread back along each input pixel's direction",
        "missing": "{path} is missing. Run cli.py sample/sample.png first.",
    },
}


def tr(key: str, **kw) -> str:
    """The text `key` in the language being drawn."""
    return STR[LANG][key].format(**kw)


@dataclass
class Mark:
    """One marked point of the photo, followed through the conversion."""

    key: str
    color: str
    photo: np.ndarray
    """Camera-frame position, metres, y up."""
    moved: np.ndarray
    """After coming `approach` metres closer along its photo ray (eyes at the origin)."""
    placed: np.ndarray
    """After the angles are opened; what the middle of the eyes sees."""

    @property
    def name(self) -> str:
        return tr(f"pt_{self.key}")

    @staticmethod
    def _lat_lon(v: np.ndarray) -> tuple[float, float]:
        r = float(np.linalg.norm(v))
        return math.degrees(math.asin(v[1] / r)), math.degrees(math.atan2(v[0], v[2]))

    @property
    def photo_lat(self) -> float:
        return self._lat_lon(self.photo)[0]

    @property
    def placed_lat(self) -> float:
        lat = self._lat_lon(self.placed)[0]
        return 0.0 if abs(lat) < 1e-6 else lat  # the throat sits at eye level: no "-0.0°"

    def eye_lon(self, eye_x: float) -> float:
        return math.degrees(math.atan2(self.placed[0] - eye_x, self.placed[2]))


@dataclass
class Scene:
    image: np.ndarray
    subject: object
    params: ConvertParams
    placed: np.ndarray
    """HxWx3 points the middle of the eyes sees."""
    marks: list[Mark]
    left: np.ndarray
    right: np.ndarray


def _scene() -> Scene:
    analysis = prepare(load_image(PHOTO))
    subject = build_subject(analysis.image, analysis.alpha, analysis.geometry)
    p = place_subject(subject)
    params = replace(
        ConvertParams(), distance=p.distance, lat=p.lat, lon=p.lon, scale=p.scale, gain=p.gain,
        origin=p.origin, approach=p.approach, near=p.near, photo_near=p.photo_near,
    )
    h, w = subject.texture.shape[:2]
    placed = render.center_points(subject, params.view()).reshape(h, w, 3)
    face = detect_face(analysis.image)
    shown = subject.texture[..., 3] > 127
    bottom = int(np.where(shown.any(axis=1))[0][-1]) - 3
    points = {
        "brow": ((face.eye_r[0] + face.eye_l[0]) / 2, (face.eye_r[1] + face.eye_l[1]) / 2, "#e4572e"),
        "throat": (face.x + face.w / 2, face.y + face.h * (1.0 + render.THROAT_BELOW_CHIN), "#2f6f4e"),
        "chest": (560, 900, "#f3a712"),
        "buckle": (600, 1225, "#29a3a3"),
        "skirt": (float(np.median(np.where(shown[bottom])[0])), bottom, "#7b4fa3"),
    }
    marks = []
    for key, (x, y, color) in points.items():
        x, y = int(round(x)), int(round(y))
        q = subject.points[y, x].astype(np.float64)
        photo = np.array([q[0], -q[1], q[2]])
        moved = photo / photo[2] * (photo[2] - p.approach)
        marks.append(Mark(key, color, photo, moved, placed[y, x].astype(np.float64)))
    sbs = np.asarray(Image.open(VR180).convert("RGB"))
    size = sbs.shape[0]
    return Scene(analysis.image, subject, params, placed, marks, sbs[:, :size], sbs[:, size:])


def _use_font() -> None:
    figlang.use_font(plt, LANG)
    plt.rcParams["font.size"] = TEXT


def _save_fig(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=100, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {(OUT / name).relative_to(ROOT).as_posix()}")


def _save(image: np.ndarray, name: str) -> None:
    Image.fromarray(image).save(OUT / name, quality=90)
    print(f"wrote {(OUT / name).relative_to(ROOT).as_posix()}")


def _eye_icon(ax, x: float, y: float, r: float) -> None:
    ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=INK, lw=2, zorder=6))
    ax.add_patch(Circle((x + r * 0.35, y), r * 0.4, facecolor=INK, zorder=7))


def _cloud(scene: Scene, which: str, stride: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Side view (forward, up) of the subject's points, and their colours."""
    s = scene.subject
    shown = s.texture[..., 3] > 127
    sel = np.zeros(shown.shape, bool)
    sel[::stride, ::stride] = True
    sel &= shown
    rgb = s.texture[..., :3][sel] / 255.0
    if which == "placed":
        pts = scene.placed[sel]
        return np.column_stack([pts[:, 2], pts[:, 1]]), rgb
    q = s.points[sel].astype(np.float64)
    z = q[:, 2] - (scene.params.approach if which == "moved" else 0.0)
    return np.column_stack([z, -q[:, 1] / q[:, 2] * z]), rgb


# 1. The VR180 camera.

def fig_capture(scene: Scene) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(21, 7.6), gridspec_kw={"width_ratios": [1.0, 1.0, 1.0]})
    ax = axes[0]
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-0.55, 1.6)
    for x, name in ((-0.32, tr("left_lens")), (0.32, tr("right_lens"))):
        ax.add_patch(Wedge((x, 0), 0.55, 0, 180, facecolor="#dbe8f3", edgecolor=RAY, lw=1.5, alpha=0.7))
        ax.add_patch(Circle((x, 0), 0.09, facecolor="#1c2430", edgecolor="#9ecbff", lw=2.5, zorder=5))
        ax.text(x, -0.22, name, ha="center", fontsize=TEXT, color=INK)
    ax.add_patch(Circle((0, 1.22), 0.17, color="#e6c2a6", zorder=4))
    ax.add_patch(Circle((0, 1.22), 0.17, fill=False, edgecolor=INK, lw=1.2, zorder=4))
    ax.text(0, 1.47, tr("subject_top"), ha="center", fontsize=TEXT, color=INK)
    for x in (-0.32, 0.32):
        ax.plot([x, 0], [0, 1.05], color=INK, lw=1.8)
    ax.annotate("", xy=(0.32, -0.42), xytext=(-0.32, -0.42), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.8})
    ax.text(0, -0.53, tr("lens_gap"), ha="center", va="top", fontsize=TEXT, color=INK)
    ax.text(-1.2, 0.58, tr("lens_sees"), fontsize=TEXT, color=MUTED)
    ax.set_title(tr("cap_title1"), fontsize=TEXT + 3, color=INK, pad=12)

    eye = np.asarray(Image.fromarray(scene.left).resize((900, 900)))
    ax = axes[1]
    ax.imshow(fisheye_equidistant(eye, 900, (255, 255, 255)))
    ax.axis("off")
    ax.text(450, 450, "+", ha="center", va="center", fontsize=28, color="white")
    ax.set_title(tr("cap_title2"), fontsize=TEXT + 3, color=INK, pad=12)

    ax = axes[2]
    ax.imshow(scene.left, extent=(-90, 90, -90, 90))
    for v in (-60, -30, 30, 60):
        ax.axvline(v, color="white", lw=1, alpha=0.6)
        ax.axhline(v, color="white", lw=1, alpha=0.6)
    ax.axhline(0, color="white", lw=2)
    ax.axvline(0, color="white", lw=2)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_yticks([-90, -45, 0, 45, 90])
    ax.set_xlabel(tr("lon_label"))
    ax.set_ylabel(tr("lat_label"))
    ax.set_title(tr("cap_title3"), fontsize=TEXT + 3, color=INK, pad=12)
    _save_fig(fig, "pipe_capture.png")


# 2. The steps of this converter.

def fig_input_and_depth(scene: Scene) -> None:
    s = scene.subject
    shown = s.texture[..., 3] > 127
    cut = np.where(shown[..., None], scene.image, 255).astype(np.uint8)
    z = np.where(shown, s.points[..., 2], np.nan)
    lo, hi = np.nanpercentile(z, [1, 99])
    fig, axes = plt.subplots(1, 3, figsize=(20, 10.5))
    axes[0].imshow(scene.image)
    axes[0].set_title(tr("in_title1"), fontsize=TEXT + 3)
    axes[1].imshow(cut)
    axes[1].set_title(tr("in_title2"), fontsize=TEXT + 3)
    im = axes[2].imshow(z, cmap="viridis_r", vmin=lo, vmax=hi)
    axes[2].set_facecolor("white")
    axes[2].set_title(tr("in_title3"), fontsize=TEXT + 3)
    for ax in axes:
        ax.axis("off")
    bar = fig.colorbar(im, ax=axes[2], fraction=0.05, pad=0.02)
    bar.set_label(tr("in_bar"))
    _save_fig(fig, "pipe_input_depth.jpg")


def _side_axes(ax, title: str) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(-0.08, 1.62)
    ax.set_ylim(-0.82, 0.62)
    ax.axhline(0, color=RAY, lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax.set_xlabel(tr("forward_label"))
    ax.set_ylabel(tr("height_label"))
    ax.grid(alpha=0.25)
    ax.set_title(title, fontsize=TEXT + 3, color=INK, pad=10)


def fig_move(scene: Scene) -> None:
    approach = scene.params.approach
    fig, ax = plt.subplots(figsize=(17, 11))
    _side_axes(ax, tr("move_title", cm=approach * 100))
    before, _rgb = _cloud(scene, "photo")
    after, rgb = _cloud(scene, "moved")
    ax.scatter(before[:, 0], before[:, 1], s=2, c="#c9d1d8", linewidths=0)
    ax.scatter(after[:, 0], after[:, 1], s=2, c=rgb, linewidths=0)
    for m in scene.marks:
        far = m.photo / m.photo[2] * 1.6
        ax.plot([0, far[2]], [0, far[1]], color=m.color, lw=1.2, alpha=0.7, zorder=2)
        ax.annotate("", xy=(m.moved[2], m.moved[1]), xytext=(m.photo[2], m.photo[1]),
                    arrowprops={"arrowstyle": "-|>", "color": m.color, "lw": 2.5, "mutation_scale": 22}, zorder=4)
        ax.scatter([m.photo[2]], [m.photo[1]], s=DOT, facecolors="white", edgecolors=m.color, linewidths=2.5, zorder=5)
        ax.scatter([m.moved[2]], [m.moved[1]], s=DOT, c=m.color, edgecolors="white", linewidths=1.5, zorder=5)
        ax.text(m.photo[2] + 0.03, m.photo[1], f"{m.name}  {m.photo[2]:.2f} → {m.moved[2]:.2f} m",
                fontsize=TEXT, color=m.color, va="center", weight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5}, zorder=6)
    _eye_icon(ax, 0, 0, 0.035)
    ax.text(0.0, -0.08, tr("camera"), ha="center", va="top", fontsize=TEXT, color=INK)
    ax.axvline(scene.params.near, color=BAD, lw=1.5, ls=(0, (5, 3)))
    ax.text(scene.params.near + 0.01, 0.56, tr("nearest", near=scene.params.near), color=BAD, fontsize=TEXT, va="top")
    # The legend shows the symbols as drawn: a hollow circle is where a marked point sits in the
    # photo, a filled one where it is after the move; the grey and the coloured dots are the subject.
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", markersize=13, markerfacecolor="white", markeredgecolor=INK,
               markeredgewidth=2.5, label=tr("legend_mark_photo")),
        Line2D([], [], marker="o", ls="", markersize=13, markerfacecolor=INK, markeredgecolor="white",
               markeredgewidth=1.5, label=tr("legend_mark_moved")),
        Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor="#c9d1d8", markeredgewidth=0,
               label=tr("legend_body_photo")),
        Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor="#977c6b", markeredgewidth=0,
               label=tr("legend_body_moved")),
    ], loc="lower right", fontsize=TEXT)
    _save_fig(fig, "pipe_step3_move.png")


def fig_widen(scene: Scene) -> None:
    gain, origin = scene.params.gain, scene.params.origin
    fig, axes = plt.subplots(1, 2, figsize=(22, 10.5))
    for ax, which, title in (
        (axes[0], "moved", tr("widen_a")),
        (axes[1], "placed", tr("widen_b", gain=gain)),
    ):
        _side_axes(ax, title)
        ax.set_xlim(-0.08, 1.2)
        cloud, rgb = _cloud(scene, which)
        ax.scatter(cloud[:, 0], cloud[:, 1], s=2, c=rgb, linewidths=0)
        _eye_icon(ax, 0, 0, 0.03)
        for m in scene.marks:
            v = m.moved if which == "moved" else m.placed
            lat = m.photo_lat if which == "moved" else m.placed_lat
            # The ray runs on until it leaves the plot, whichever edge comes first.
            reach = min(1.15 / v[2], 0.8 / max(abs(v[1]), 1e-6))
            ax.plot([0, v[2] * reach], [0, v[1] * reach], color=m.color, lw=1.6, zorder=2)
            ax.scatter([v[2]], [v[1]], s=DOT, c=m.color, edgecolors="white", linewidths=1.5, zorder=5)
            ax.text(v[2] - 0.04, v[1], f"{m.name} {lat:+.1f}°", fontsize=TEXT, color=m.color, va="center",
                    ha="right", weight="bold", zorder=6,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5})
    ax = axes[1]
    floor = math.radians(render.BODY_FLOOR_DEG)
    ax.plot([0, 0.8 / math.tan(-floor)], [0, -0.8], color=BAD, lw=2, ls=(0, (5, 3)))
    ax.text(0.1, -0.805, tr("floor", deg=render.BODY_FLOOR_DEG),
            color=BAD, fontsize=TEXT, va="bottom", zorder=7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.5})
    fig.text(0.5, 0.0,
             tr("widen_note", origin=origin, gain=gain),
             ha="center", fontsize=TEXT + 1, color=INK)
    _save_fig(fig, "pipe_step4_widen.png")


def fig_width(scene: Scene) -> None:
    """Why the longitude is opened more away from eye level: the width seen shrinks with cos(latitude)."""
    gain = scene.params.gain
    rows = [m for m in scene.marks if m.key in ("brow", "chest", "buckle")]
    fig, ax = plt.subplots(figsize=(18, 7.5))
    ax.set_xlim(0, 16)
    ax.set_ylim(-1.4, 4.4)
    ax.axis("off")
    ax.text(5.0, 4.05, tr("width_plain", gain=gain), ha="center", fontsize=TEXT + 2, color=MUTED)
    ax.text(11.6, 4.05, tr("width_more"), ha="center", fontsize=TEXT + 2, color=MUTED)
    for i, m in enumerate(rows):
        y = 3.0 - i * 1.4
        plain = math.cos(math.radians(m.placed_lat)) / math.cos(math.radians(m.photo_lat))
        ax.add_patch(plt.Rectangle((5.0 - plain * 1.4, y - 0.28), plain * 2.8, 0.56, color=m.color))
        ax.add_patch(plt.Rectangle((11.6 - 1.4, y - 0.28), 2.8, 0.56, color=m.color))
        ax.text(0.1, y, f"{m.name}\n{m.photo_lat:+.1f}° → {m.placed_lat:+.1f}°", va="center", fontsize=TEXT + 1, color=INK)
        ax.text(5.0, y - 0.55, tr("width_seen", w=plain), ha="center", va="top", fontsize=TEXT, color=INK)
        ax.text(11.6, y - 0.55, tr("width_seen", w=1.0), ha="center", va="top", fontsize=TEXT, color=INK)
    ax.annotate("", xy=(9.6, 1.6), xytext=(7.0, 1.6), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 2.5, "mutation_scale": 25})
    ax.text(0.1, -1.1,
            tr("width_note"),
            fontsize=TEXT + 1, color=INK)
    _save_fig(fig, "pipe_step4_width.png")


def fig_eyes(scene: Scene) -> None:
    """Top view: each eye sees each point from its own side."""
    half = IPD_M / 2
    rows = [m for m in scene.marks if m.key in ("brow", "chest", "buckle", "skirt")]
    fig, ax = plt.subplots(figsize=(18, 10.5))
    widen = 6.0
    ax.set_xlim(-0.45, 1.0)
    ax.set_ylim(-0.12, 1.02)
    ax.axis("off")
    for ex, label in ((-half * widen, tr("left_eye")), (half * widen, tr("right_eye"))):
        _eye_icon(ax, ex, 0, 0.025)
        ax.text(ex, -0.05, label, ha="center", va="top", fontsize=TEXT + 1, color=INK)
    # Every point is drawn straight ahead, at its real forward distance: the nearer
    # one opens the wider angle between the two eyes' lines.
    for m in sorted(rows, key=lambda m: -m.placed[2]):
        z = m.placed[2]
        for ex in (-half * widen, half * widen):
            ax.plot([ex, 0], [0, z], color=m.color, lw=2.2)
        ax.scatter([0], [z], s=DOT, c=m.color, edgecolors="white", linewidths=1.5, zorder=5)
    for i, m in enumerate(sorted(rows, key=lambda m: -m.placed[2])):
        z = m.placed[2]
        diff = m.eye_lon(-half) - m.eye_lon(half)
        ax.annotate(tr("eyes_pair", name=m.name, z=z, diff=diff), (0.01, z), (0.3, 0.95 - 0.13 * i),
                    fontsize=TEXT + 2, color=m.color, weight="bold", va="center",
                    arrowprops={"arrowstyle": "-", "color": m.color, "lw": 1.2})
    ax.text(-0.43, 1.0, tr("eyes_note"),
            fontsize=TEXT, color=MUTED, va="top")
    ax.set_title(tr("eyes_title"), fontsize=TEXT + 3, color=INK, pad=10)
    _save_fig(fig, "pipe_step5_eyes.png")


def fig_forward(scene: Scene) -> None:
    """Why the inward shift uses the forward distance, shown on the lowest point."""
    half = IPD_M / 2
    m = next(m for m in scene.marks if m.key == "skirt")
    forward = float(m.placed[2])
    slant = float(np.linalg.norm(m.placed))
    by_forward = m.eye_lon(-half) - m.eye_lon(half)
    # The same two eyes, if the shift were taken over the slant length instead.
    lon = math.atan2(m.placed[0], m.placed[2])
    by_slant = math.degrees(
        math.atan2(slant * math.sin(lon) + half, slant * math.cos(lon))
        - math.atan2(slant * math.sin(lon) - half, slant * math.cos(lon))
    )
    fig, axes = plt.subplots(1, 2, figsize=(21, 9), gridspec_kw={"width_ratios": [1.1, 1.0]})
    ax = axes[0]
    ax.set_aspect("equal")
    ax.set_xlim(-0.1, 1.0)
    ax.set_ylim(-0.85, 0.2)
    ax.axis("off")
    _eye_icon(ax, 0, 0, 0.025)
    ax.text(0, 0.05, tr("eye"), ha="center", fontsize=TEXT + 1, color=INK)
    ax.plot([0, forward], [0, 0], color=INK, lw=3)
    ax.plot([forward, forward], [0, m.placed[1]], color=RAY, lw=2, ls=(0, (4, 3)))
    ax.plot([0, forward], [0, m.placed[1]], color=BAD, lw=3)
    ax.scatter([forward], [m.placed[1]], s=DOT * 1.3, c=m.color, edgecolors="white", linewidths=1.5, zorder=5)
    ax.text(forward / 2, 0.04, tr("fwd_len", v=forward), ha="center", fontsize=TEXT + 2, color=INK)
    ax.text(forward * 0.30, m.placed[1] * 0.5, tr("slant_len", v=slant), ha="right", fontsize=TEXT + 2, color=BAD)
    ax.text(forward + 0.03, m.placed[1], tr("fwd_point", name=m.name, lat=m.placed_lat), fontsize=TEXT + 1, color=m.color, va="center")
    ax.set_title(tr("fwd_title"), fontsize=TEXT + 3, color=INK, pad=10)

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    for y, deg, color, label in ((4.2, by_forward, m.color, tr("fwd_bar1")),
                                 (1.8, by_slant, BAD, tr("fwd_bar2"))):
        length = deg / by_forward * 8.0
        ax.add_patch(plt.Rectangle((1.0, y - 0.35), length, 0.7, color=color))
        ax.text(1.0, y + 0.6, label, fontsize=TEXT + 2, color=INK)
        ax.text(1.0 + length + 0.15, y, f"{deg:.2f}°", va="center", fontsize=TEXT + 3, color=color, weight="bold")
    ax.set_title(tr("fwd_diff"), fontsize=TEXT + 3, color=INK, pad=10)
    fig.text(0.5, 0.02,
             tr("fwd_note"),
             ha="center", fontsize=TEXT + 1, color=INK)
    _save_fig(fig, "pipe_step5_forward.png")


def fig_equirect(scene: Scene) -> None:
    """The marked points on the real left and right eyes of sample_LR_180.jpg."""
    half = IPD_M / 2
    size = scene.left.shape[0]
    lon0, lon1, lat0, lat1 = -45.0, 45.0, -62.0, 34.0
    c0, c1 = int((lon0 + 90) / 180 * size), int((lon1 + 90) / 180 * size)
    r0, r1 = int((90 - lat1) / 180 * size), int((90 - lat0) / 180 * size)
    fig, axes = plt.subplots(1, 2, figsize=(22, 12.5))
    for ax, eye, ex, title in ((axes[0], scene.left, -half, tr("left_eye")), (axes[1], scene.right, half, tr("right_eye"))):
        ax.imshow(eye[r0:r1, c0:c1], extent=(lon0, lon1, lat0, lat1))
        ax.axvline(0, color="white", lw=1.5, ls=(0, (4, 3)))
        ax.axhline(0, color="white", lw=1.5, ls=(0, (4, 3)))
        for m in scene.marks:
            lon = m.eye_lon(ex)
            ax.scatter([lon], [m.placed_lat], s=DOT, c=m.color, edgecolors="white", linewidths=2, zorder=5)
            ax.text(lon + 2.5, m.placed_lat, tr("eq_point", name=m.name, lat=m.placed_lat, lon=lon), fontsize=TEXT,
                    color=m.color, va="center", weight="bold",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5})
        ax.set_xlabel(tr("lon_label"))
        ax.set_ylabel(tr("lat_label"))
        ax.set_title(tr("eq_title", eye=title), fontsize=TEXT + 3, color=INK, pad=10)
    _save_fig(fig, "pipe_step6_equirect.jpg")


# 4. Back from the sphere to a flat photo.

def fig_back_to_photo(scene: Scene) -> float:
    """Read the left eye of sample_LR_180.jpg back through each photo pixel's own direction."""
    half = IPD_M / 2
    q = scene.placed
    lat = np.degrees(np.arcsin(np.clip(q[..., 1] / np.linalg.norm(q, axis=-1), -1, 1)))
    lon = np.degrees(np.arctan2(q[..., 0] + half, q[..., 2]))
    again = sample_equirect(scene.left, lon.astype(np.float32), lat.astype(np.float32), tuple(int(v) for v in SLATE))
    shown = scene.subject.texture[..., 3] > 127
    inner = shown.copy()
    import cv2

    inner = cv2.erode(inner.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    error = float(np.abs(again.astype(np.int16) - scene.image.astype(np.int16))[inner].mean())
    cut = np.where(shown[..., None], scene.image, SLATE).astype(np.uint8)
    fig, axes = plt.subplots(1, 2, figsize=(16, 12))
    axes[0].imshow(cut)
    axes[0].set_title(tr("back_in"), fontsize=TEXT + 3)
    axes[1].imshow(again)
    axes[1].set_title(tr("back_out"), fontsize=TEXT + 3)
    for ax in axes:
        ax.axis("off")
    _save_fig(fig, "pipe_back_to_photo.jpg")
    return error


def draw_all(scene: Scene) -> float:
    OUT.mkdir(parents=True, exist_ok=True)
    _use_font()
    fig_capture(scene)
    fig_input_and_depth(scene)
    fig_move(scene)
    fig_widen(scene)
    fig_width(scene)
    fig_eyes(scene)
    fig_forward(scene)
    fig_equirect(scene)
    return fig_back_to_photo(scene)


def main(argv: list[str] | None = None) -> int:
    global LANG, OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=[*figlang.LANGS, "all"], default="ja",
                    help="language of the text in the figures (default: ja)")
    args = ap.parse_args(argv)
    if not VR180.exists():
        LANG = "en" if args.lang == "en" else "ja"
        print(tr("missing", path=VR180.relative_to(ROOT)), file=sys.stderr)
        return 1
    scene = _scene()
    error = 0.0
    for lang in figlang.languages(args.lang):
        LANG, OUT = lang, figlang.images_dir(ROOT, lang)
        error = draw_all(scene)
    p = scene.params
    print(f"gain {p.gain:.3f}, origin {p.origin:.2f} deg, approach {p.approach:.3f} m")
    for m in scene.marks:
        print(
            f"{m.key}: photo z {m.photo[2]:.3f} lat {m.photo_lat:+.2f} -> moved z {m.moved[2]:.3f} -> "
            f"placed lat {m.placed_lat:+.2f} forward {m.placed[2]:.3f} slant {np.linalg.norm(m.placed):.3f}, "
            f"left {m.eye_lon(-IPD_M / 2):+.2f} right {m.eye_lon(IPD_M / 2):+.2f}"
        )
    print(f"read back from the left eye: mean difference {error:.1f} / 255 inside the cut-out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
