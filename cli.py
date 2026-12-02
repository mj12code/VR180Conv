"""Batch-convert flat photos and MP4 clips to side-by-side VR180."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from vr180conv import export, render
from vr180conv.measure import NoFaceError
from vr180conv.pipeline import (
    BACKGROUNDS, DEFAULT_OUTPUT, IPD_M, IPD_RANGE_MM, OUTPUT_SIZES, ConvertParams, analyze, check_ipd_mm, convert,
    load_image, prepare,
)
from vr180conv.reference import match_or_none, measure_reference
from vr180conv.scene import build_subject
from vr180conv.stabilize import MODES
from vr180conv.framing import Placement, blank_sbs, place_subject
from vr180conv.video import VideoError, convert_video

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4"}


def collect_inputs(paths: list[str]) -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    for p in map(Path, paths):
        candidates = sorted(p.iterdir()) if p.is_dir() else [p]
        for f in candidates:
            if f.stem.endswith(export.VR180_SUFFIX):
                continue
            kind = {ext: "image" for ext in IMAGE_EXTS} | {ext: "video" for ext in VIDEO_EXTS}
            if f.suffix.lower() in kind:
                files.append((kind[f.suffix.lower()], f))
    return files


def parse_background(value: str) -> tuple[int, int, int]:
    if value in BACKGROUNDS:
        return BACKGROUNDS[value]
    rgb = tuple(int(c) for c in value.split(","))
    if len(rgb) != 3 or not all(0 <= c <= 255 for c in rgb):
        raise argparse.ArgumentTypeError(f"background must be one of {list(BACKGROUNDS)} or R,G,B: {value}")
    return rgb


def _ipd_mm(value: str) -> float:
    try:
        return check_ipd_mm(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", help="image or MP4 files, or folders")
    ap.add_argument("-o", "--output-dir", default="outputs")
    ap.add_argument("--output", choices=list(OUTPUT_SIZES), default=DEFAULT_OUTPUT)
    ap.add_argument("--distance", type=float, default=None,
                    help="distance from the eyes to the nearest point, metres (default 0.60)")
    ap.add_argument("--lat", type=float, default=None,
                    help="where the throat appears, degrees, negative = below eye level (default: the throat, usually eye level)")
    ap.add_argument("--lon", type=float, default=None,
                    help="where the head appears sideways, degrees (default: its place in the photo)")
    ap.add_argument("--scale", type=float, default=None,
                    help="size relative to life size at 0.60 m (default: 1)")
    ap.add_argument("--relief", type=float, default=1.0,
                    help="share of the estimated depth used (1 = the estimated depth in metres, 0 = flat)")
    ap.add_argument("--ipd", type=_ipd_mm, default=IPD_M * 1000.0,
                    help=f"distance between your eyes in mm, as set on the headset "
                         f"({IPD_RANGE_MM[0]:g}-{IPD_RANGE_MM[1]:g}, default {IPD_M * 1000.0:g})")
    ap.add_argument("--background", default="slate",
                    help="slate (default), black, green (chroma key for passthrough), or R,G,B")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--no-match", action="store_true",
                    help=f"do not frame the body; use fixed values ({render.NEAR_BODY_M} m, 0 deg)")
    ap.add_argument("--lock-placement", action="store_true",
                    help="video: use the first shot's placement for every shot")
    ap.add_argument("--stabilize", choices=list(MODES), default="shake",
                    help="video: remove the camera's shake and keep pans (shake), keep the camera as shot (off), "
                         "or hold the first frame's direction for each shot (full)")
    ap.add_argument("--matte", choices=["steady", "frame"], default="steady",
                    help="video: keep one subject's cut-out steady through each shot with SAM 2 (steady), "
                         "or cut out each frame on its own (frame)")
    ap.add_argument("--qp", type=int, default=20, help="HEVC quantiser for video (lower is sharper)")
    ap.add_argument("--reference", default=None,
                    help="match the face to this reference VR180 image instead of framing the body")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    manual = args.distance is not None or args.lat is not None
    if args.no_match and args.reference:
        ap.error("--reference cannot be combined with --no-match")
    if manual and args.reference:
        ap.error("--reference cannot be combined with --distance / --lat")

    base = ConvertParams(
        output=args.output,
        lon=0.0 if args.lon is None else args.lon,
        scale=1.0 if args.scale is None else args.scale,
        relief=args.relief,
        ipd_mm=args.ipd,
        background=parse_background(args.background),
        jpeg_quality=args.quality,
    )
    near = render.NEAR_BODY_M if args.distance is None else args.distance
    fixed = replace(
        base,
        distance=near,
        lat=0.0 if args.lat is None else args.lat,
        near=near,
    )

    if args.reference:
        try:
            ref = measure_reference(args.reference)
        except NoFaceError:
            print(f"no face found in the reference image: {args.reference}", file=sys.stderr)
            return 1
        target_height, target_lat = ref.face_height_deg, ref.face_lat_deg
        print(f"reference {args.reference}: face {ref.face_height_deg:.1f} deg high, {ref.face_lat_deg:.1f} deg lat")

    files = collect_inputs(args.inputs)
    if not files:
        print("no input images or videos found", file=sys.stderr)
        return 1

    use_frame = not args.no_match
    for kind, f in files:
        if kind == "video":
            if _convert_video(f, args, base, near) != 0:
                return 1
            continue
        analysis = prepare(load_image(f)) if use_frame and not args.reference else analyze(load_image(f))
        if analysis is None:
            eye = OUTPUT_SIZES[args.output]
            out = export.save_jpeg(
                blank_sbs(eye, base.background), export.output_path(f, args.output_dir), base.jpeg_quality,
            )
            print(f"{f.name}: no foreground, writing the background colour -> {out}")
            continue
        params = fixed
        if use_frame and args.reference:
            hit = match_or_none(analysis, target_height_deg=target_height, target_lat_deg=target_lat)
            if hit is None:
                print(f"{f.name}: no face found, using fixed values", file=sys.stderr)
            else:
                matched, _ = hit
                params = replace(base, distance=matched.distance, lat=matched.lat)
                print(f"{f.name}: matched distance {params.distance:.3f} m, lat {params.lat:.2f} deg")
        elif use_frame:
            if analysis.subject is None:
                analysis.subject = build_subject(analysis.image, analysis.alpha, analysis.geometry)
            placed = place_subject(analysis.subject, near_m=near, aim_deg=args.lat)
            if args.lon is not None or args.scale is not None:
                placed = replace(
                    placed,
                    lon=placed.lon if args.lon is None else args.lon,
                    scale=placed.scale if args.scale is None else args.scale,
                )
            params = replace(
                base,
                distance=placed.distance, lat=placed.lat, lon=placed.lon, scale=placed.scale,
                gain=placed.gain, origin=placed.origin, approach=placed.approach,
                near=placed.near, photo_near=placed.photo_near,
            )
            if placed.kind == "face":
                throat = render.throat_latitude(analysis.subject, placed.gain, placed.origin)
                print(
                    f"{f.name}: nearest point at {near:.2f} m, throat {throat:.1f} deg, "
                    f"life-size gain {placed.gain:.2f}, head {params.distance:.3f} m, "
                    f"lon {params.lon:.2f} deg, scale {params.scale:.3f}"
                )
            else:
                print(
                    f"{f.name}: no face, foreground centred, nearest point at {near:.2f} m, "
                    f"life-size gain {placed.gain:.2f}"
                )
        result = convert(analysis, params)
        out = export.save_jpeg(result.sbs, export.output_path(f, args.output_dir), params.jpeg_quality)
        print(f"{f} -> {out}")
    return 0


def _convert_video(path: Path, args, base: ConvertParams, near: float) -> int:
    from tqdm import tqdm

    out = Path(args.output_dir) / f"{path.stem}{export.VR180_SUFFIX}.mp4"
    fixed = None
    if args.no_match:
        fixed = Placement(
            near, 0.0 if args.lat is None else args.lat,
            0.0 if args.lon is None else args.lon,
            1.0 if args.scale is None else args.scale,
            1.0, 0.0, 0.0, 0.0, near, "fixed",
        )
    bar = tqdm(total=1, unit="frame", desc=path.name)
    try:
        convert_video(
            path, out, base,
            near=None if args.distance is None else args.distance,
            aim=args.lat, lon=args.lon, scale=args.scale,
            lock_placement=args.lock_placement and fixed is None,
            placement=fixed, stabilize=args.stabilize, matte=args.matte, qp=args.qp,
            progress=lambda done, total: _tick(bar, done, total),
        )
    except VideoError as exc:
        print(f"{path}: {exc}", file=sys.stderr)
        return 1
    finally:
        bar.close()
    print(f"{path} -> {out}")
    return 0


def _tick(bar, done: int, total: int) -> None:
    bar.total = total
    bar.n = done
    bar.refresh()


if __name__ == "__main__":
    sys.exit(main())
