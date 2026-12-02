"""Turn an MP4 into a side-by-side VR180 HEVC MP4.

Each decoded frame goes through the still-photo conversion, placed by its
shot rather than on its own (see `measure_clip`). Frames with no foreground
become the plain background colour, and one or two empty frames in a row
repeat the previous picture instead of flashing. Audio samples are copied
into the output without being encoded again.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .color import rgb_to_abgr
from .framing import (
    FrameHold, Placement, ShotPlacement, blank_sbs, blob_anchor, flow_frame, frame_gains, frame_signature,
    pose_frame, scale_step,
    scale_corrections, shot_ids, shot_placement, steady_fov,
)
from .measure import detect_face
from . import stabilize as steady
from . import video_matting
from .mp4 import (
    HevcMp4Writer,
    Movie,
    Mp4Error,
    annexb_nals,
    annexb_to_sample,
    hevc_hvcc,
    open_movie,
    parse_with_pyav,
    presentation_durations,
    sample_to_annexb,
)
from .pipeline import OUTPUT_SIZES, Analysis, ConvertParams, convert, matte_frame, prepare
from .scene import build_subject, face_scale

_CODECS = {"h264": "H264", "hevc": "HEVC", "av1": "AV1"}


class VideoError(RuntimeError):
    """The clip could not be decoded, converted or stored."""


def first_frame(path: str | Path) -> np.ndarray:
    """RGB uint8 of the first displayed frame. Used to preview a clip."""
    path = Path(path)
    frames = _decoded_frames(path, open_movie(path))
    rgb, _duration = next(frames)
    frames.close()
    return rgb


FOV_STRIDE = 4
"""Every this many foreground frames, MoGe also guesses the field of view freely."""


@dataclass
class ClipFrame:
    """One analysed frame of a clip, ready to draw."""

    analysis: Analysis | None
    duration: int
    placed: Placement | None = None
    shot: int | None = None
    face: bool = False
    fov_x: float = 0.0
    """Horizontal field of view MoGe was given, in degrees."""
    depth: float = 0.0
    """Median subject depth before the scale correction, in metres."""
    step: float | None = None
    """`scale_step` from the previous frame of the same shot."""
    life: float | None = None
    """The factor this frame's face alone asks for (`scene.face_scale`)."""
    rescale: float = 1.0
    """Factor the subject's points were multiplied by."""
    turn: float = 0.0
    """Degrees the subject was turned to take out the camera's shake."""


def convert_video(
    path: str | Path,
    output_path: str | Path,
    params: ConvertParams,
    *,
    near: float | None = None,
    aim: float | None = None,
    lon: float | None = None,
    scale: float | None = None,
    lock_placement: bool = False,
    placement: Placement | None = None,
    stabilize: str = "shake",
    matte: str = "steady",
    qp: int = 20,
    progress=None,
) -> Path:
    """Write `output_path` as HEVC side-by-side VR180.

    The clip is cut into shots, and each shot is measured as a whole (see
    `measure_clip`): one field of view, a steady metric scale and one
    `ShotPlacement`. Every frame then sits where its own anchor lands, so the
    subject's motion is kept and MoGe's per-frame guesses are not.
    `lock_placement` uses the first shot's placement for every shot.
    `placement`, when given, is drawn as-is on every foreground frame (the
    fixed card of `cli.py --no-match`). `near` and `aim` are the nearest-point
    distance and the throat (or blob centre) latitude; `lon` turns each shot
    sideways so its median head sits there; `scale` resizes the body.
    `stabilize` is one of `stabilize.MODES` (default: remove the camera's
    shake, keep its pans). `matte` is "steady" (SAM 2 follows one subject
    through each shot; needs the `sam2` package) or "frame" (BiRefNet on each
    frame alone)."""
    path = Path(path)
    output_path = Path(output_path)
    movie = open_movie(path)
    expected = len(movie.video.samples)
    if expected == 0:
        raise VideoError("the video track has no samples")
    eye = OUTPUT_SIZES[params.output]
    blank = blank_sbs(eye, params.background)
    passes = 1 if placement is not None else 3
    tick = None if progress is None else (lambda done, offset: progress(offset + done, expected * passes))
    if placement is None:
        frames = measure_clip(
            path, movie, params, near=near, aim=aim, lon=lon, scale=scale,
            lock_placement=lock_placement, stabilize=stabilize, matte=matte, progress=tick,
        )
        pictures = _drawn_frames(frames, params, blank)
    else:
        pictures = _fixed_frames(_decoded_frames(path, movie), params, blank, placement)
    writer = HevcMp4Writer(output_path, eye * 2, eye, movie.video.timescale or 1)
    writer.start()
    seen = 0
    try:
        encoder, pending = _open_encoder(writer, movie, eye, qp)
        for frame, duration in pictures:
            seen += 1
            _write_frame(encoder, writer, pending, frame, duration)
            if tick is not None:
                tick(seen, expected * (passes - 1))
        _flush_encoder(encoder, writer, pending)
        if seen != expected or pending:
            raise VideoError(
                f"decoded {seen} frames from {expected} samples; the audio was not copied"
            )
        for audio in movie.audios:
            writer.add_audio(
                audio.sample_entry, audio.timescale, audio.language,
                [(movie.sample_bytes(sample), sample.duration) for sample in audio.samples],
            )
        writer.finish()
    except Exception:
        writer.abort()
        raise
    return output_path


def shot_face_scale(lives: list[float | None], steadied) -> float:
    """The one factor that gives a shot's face an adult's size.

    `lives` are the factors the frames ask for on their own estimates, and
    `steadied` the factors already applied against the scale wobble. The
    median over the frames with a face of what is still needed; 1 without one."""
    needed = [life / float(f) for life, f in zip(lives, steadied) if life is not None]
    return float(np.median(needed)) if needed else 1.0


def clip_fps(movie: Movie) -> float:
    durations = presentation_durations(movie.video.samples)
    total = sum(durations) or 1
    return len(durations) * (movie.video.timescale or 1) / total


def measure_clip(
    path: str | Path,
    movie: Movie,
    params: ConvertParams,
    *,
    near: float | None = None,
    aim: float | None = None,
    lon: float | None = None,
    scale: float | None = None,
    lock_placement: bool = False,
    stabilize: str = "shake",
    matte: str = "steady",
    progress=None,
) -> list[ClipFrame]:
    """Analyse every frame and place it by its shot.

    Pass 1 cuts out each frame, finds the shots (cuts and runs of empty
    frames) and lets MoGe guess the field of view on every `FOV_STRIDE`-th
    foreground frame. Pass 2 decodes the clip again and runs MoGe with the
    shot's steady field of view, so the metric scale no longer follows a
    per-frame guess. Pass 1 also follows the background from frame to frame,
    and each subject is turned back by the camera's shake (`stabilize`)
    before anything is measured on it. With `matte="steady"`, SAM 2 then
    follows the subject through each shot and keeps every frame's matte to
    that one subject (`video_matting`). Each shot's remaining scale wobble is
    divided out (`scale_step`, `scale_corrections`), one `ShotPlacement` is chosen for it,
    and each frame opens to life size at its own depth (`frame_gains`)."""
    from .geometry import estimate_geometry

    if matte not in ("steady", "frame"):
        raise ValueError(f"matte must be 'steady' or 'frame': {matte}")
    if matte == "steady" and not video_matting.available():
        print("SAM 2 (the sam2 package) is not installed; each frame is cut out on its own.")
        matte = "frame"
    store = video_matting.FrameStore() if matte == "steady" else None
    try:
        return _measure(path, movie, params, near, aim, lon, scale, lock_placement, stabilize, store, progress,
                        estimate_geometry)
    finally:
        if store is not None:
            store.close()


def _measure(path, movie, params, near, aim, lon, scale, lock_placement, stabilize, store, progress,
             estimate_geometry) -> list[ClipFrame]:
    path = Path(path)
    fps = clip_fps(movie)
    near_m = params.near if near is None else float(near)

    durations: list[int] = []
    mattes: list[np.ndarray | None] = []
    faces: list[bool] = []
    signatures: list[np.ndarray] = []
    samples: dict[int, float] = {}
    tracks: list = []
    tracker = steady.Tracker()
    foreground = 0
    for index, (rgb, duration) in enumerate(_decoded_frames(path, movie)):
        image, alpha, face = matte_frame(rgb)
        tracks.append(None if stabilize == "off" else tracker.step(image, alpha))
        if store is not None and alpha is not None:
            store.add(index, image)
        durations.append(duration)
        signatures.append(frame_signature(image))
        faces.append(face)
        mattes.append(None if alpha is None else np.round(alpha * 255).astype(np.uint8))
        if alpha is not None:
            if foreground % FOV_STRIDE == 0:
                samples[index] = estimate_geometry(image).fov[0]
            foreground += 1
        if progress is not None:
            progress(index + 1, 0)
    count = len(durations)
    shots = shot_ids(signatures, [m is not None for m in mattes])
    members: dict[int, list[int]] = {}
    for index, shot in enumerate(shots):
        if shot is not None:
            members.setdefault(shot, []).append(index)
    fov_of: dict[int, float] = {}
    for shot, indices in members.items():
        known = [(pos, samples[i]) for pos, i in enumerate(indices) if i in samples]
        if not known:
            continue
        fov = steady_fov([p for p, _f in known], [f for _p, f in known], len(indices), fps)
        fov_of.update(zip(indices, (float(v) for v in fov)))
    kind_of = {
        shot: "face" if sum(faces[i] for i in indices) * 2 >= len(indices) else "blob"
        for shot, indices in members.items()
    }

    turns: dict[int, np.ndarray] = {}
    for shot, indices in members.items():
        if stabilize == "off" or indices[0] not in fov_of:
            continue
        span = range(indices[0], indices[-1] + 1)
        rotations = [None]
        for index in span[1:]:
            fov = fov_of.get(index, fov_of.get(index - 1))
            track = tracks[index]
            rotations.append(
                None if track is None or fov is None else steady.rotation_between(*track, fov)
            )
            if index not in fov_of and fov is not None:
                fov_of[index] = fov  # an empty frame held inside the shot carries the angle on
        for index, turn in zip(span, steady.corrections(rotations, fps, stabilize)):
            if shots[index] == shot:
                turns[index] = turn
    tracks.clear()

    if store is not None:
        for shot, indices in members.items():
            steadied = video_matting.refine_shot(
                store, indices, {i: mattes[i].astype(np.float32) / 255.0 for i in indices},
            )
            for i, alpha in steadied.items():
                mattes[i] = np.round(alpha * 255).astype(np.uint8)

    frames = [ClipFrame(None, durations[i], shot=shots[i], face=faces[i]) for i in range(count)]
    previous = None
    for index, (rgb, _duration) in enumerate(_decoded_frames(path, movie)):
        if index >= count:
            break
        frame = frames[index]
        if frame.shot is not None:
            alpha = mattes[index].astype(np.float32) / 255.0
            analysis = prepare(rgb, alpha=alpha, fov_x=fov_of.get(index))
            if index not in fov_of:
                # A shot too short for a sample keeps the first guess for the rest.
                for later in members[frame.shot]:
                    fov_of.setdefault(later, analysis.geometry.fov[0])
            # One face scale per shot, below: frame by frame it would wobble.
            analysis.subject = build_subject(analysis.image, analysis.alpha, analysis.geometry, life_size=False)
            current = flow_frame(analysis.image, analysis.alpha, analysis.subject.points[..., 2])
            if previous is not None and shots[index - 1] == frame.shot:
                frame.step = scale_step(previous, current)
            previous = current
            if kind_of[frame.shot] == "face":
                found = face_scale(
                    analysis.subject.points, analysis.image,
                    analysis.subject.texture[..., 3].astype(np.float32) / 255.0,
                )
                frame.life = None if found is None else found.factor
            analysis.geometry = None
            analysis.alpha = None
            subject = analysis.subject
            if index in turns:
                steady.turn_subject(subject, turns[index])
                frame.turn = steady.angle_deg(turns[index])
            face = detect_face(subject.texture[..., :3]) if kind_of[frame.shot] == "face" else None
            if kind_of[frame.shot] == "blob":
                blob_anchor(subject)
            shown = (subject.texture[..., 3] > 127) & (subject.points[..., 2] > 1e-3)
            frame.analysis = analysis
            frame.face = face is not None
            frame.fov_x = float(subject.fov[0])
            frame.depth = float(np.median(subject.points[..., 2][shown])) if shown.any() else 0.0
        mattes[index] = None
        if progress is not None:
            progress(index + 1, count)

    placements: dict[int, ShotPlacement] = {}
    for shot, indices in members.items():
        live = [i for i in indices if frames[i].analysis is not None and frames[i].depth > 0.0]
        if not live:
            continue
        factors = scale_corrections([frames[i].step for i in live], fps)
        life = shot_face_scale([frames[i].life for i in live], factors)
        for i, factor in zip(live, factors * life):
            subject = frames[i].analysis.subject
            subject.points = (subject.points * np.float32(factor)).astype(np.float32)
            subject.anchor = (subject.anchor * np.float32(factor)).astype(np.float32)
            frames[i].rescale = float(factor)
        placements[shot] = shot_placement(
            [frames[i].analysis.subject for i in live], [frames[i].face for i in live], near_m, aim,
        )
    if lock_placement and placements:
        first = placements[min(placements)]
        placements = {shot: first for shot in placements}

    for shot, indices in members.items():
        if shot not in placements:
            continue
        live = [i for i in indices if frames[i].analysis is not None]
        gains = frame_gains([frames[i].analysis.subject for i in live], placements[shot], fps)
        posed = {
            i: pose_frame(
                frames[i].analysis.subject, placements[shot], 0.0, 1.0 if scale is None else scale, gain,
            )
            for i, gain in zip(live, gains)
        }
        offset = 0.0 if lon is None or not posed else float(lon) - float(np.median([p.lon for p in posed.values()]))
        for i, placed in posed.items():
            frames[i].placed = replace(placed, lon=placed.lon + offset)
    return frames


def _drawn_frames(frames: list[ClipFrame], params: ConvertParams, blank: np.ndarray):
    """Draw each measured frame; `FrameHold` bridges one or two empty frames."""
    hold = FrameHold()
    for frame in frames:
        picture = None
        present = frame.analysis is not None and frame.placed is not None
        if present:
            picture = convert(frame.analysis, _with_placement(params, frame.placed)).sbs
            frame.analysis = None
        yield hold.step(present, picture, blank), frame.duration


def _fixed_frames(decoded, params: ConvertParams, blank: np.ndarray, placement: Placement):
    """Draw every foreground frame with one fixed placement, as it is decoded."""
    hold = FrameHold()
    for rgb, duration in decoded:
        analysis = prepare(rgb)
        picture = None
        if analysis is not None:
            picture = convert(analysis, _with_placement(params, placement)).sbs
        yield hold.step(analysis is not None, picture, blank), duration


def transcode_rgb(frames: list[np.ndarray], path: str | Path, timescale: int = 30) -> list[np.ndarray]:
    """Encode RGB frames as HEVC in an MP4 and decode them back. For tests."""
    if not frames:
        return []
    height, width = frames[0].shape[:2]
    writer = HevcMp4Writer(path, width, height, timescale)
    writer.start()
    try:
        nvc = _nvc()
        encoder = _create_encoder(nvc, width, height, float(timescale), 20)
        extra = bytes(encoder.GetSequenceParams() or b"")
        if extra:
            writer.set_hvcc(hevc_hvcc(annexb_nals(extra)))
        pending: list[int] = []
        for frame in frames:
            _write_frame(encoder, writer, pending, frame, 1)
        _flush_encoder(encoder, writer, pending)
        if pending:
            raise VideoError("the encoder kept frames after the flush")
        writer.finish()
    except Exception:
        writer.abort()
        raise
    movie = open_movie(path)
    return [rgb for rgb, _duration in _decode(movie)]


def _with_placement(params: ConvertParams, placed: Placement) -> ConvertParams:
    return replace(
        params,
        distance=placed.distance, lat=placed.lat, lon=placed.lon, scale=placed.scale,
        gain=placed.gain, origin=placed.origin, approach=placed.approach,
        near=placed.near, photo_near=placed.photo_near,
    )


def _decoded_frames(path: Path, movie: Movie):
    frames = _decode(movie)
    try:
        first = next(frames)
    except StopIteration:
        frames.close()
        try:
            movie = parse_with_pyav(path)
        except Mp4Error as exc:
            raise VideoError(f"the decoder returned no frames ({exc})") from exc
        frames = _decode(movie)
        try:
            first = next(frames)
        except StopIteration:
            frames.close()
            raise VideoError("the decoder returned no frames") from None
    yield first
    yield from frames


def _decode(movie: Movie):
    nvc = _nvc()
    codec = getattr(nvc.cudaVideoCodec, _CODECS[movie.video.codec])
    decoder = nvc.CreateDecoder(
        gpuid=0, codec=codec, usedevicememory=True, outputColorType=nvc.OutputColorType.RGB,
    )
    durations = presentation_durations(movie.video.samples)
    produced = 0
    for sample in sorted(movie.video.samples, key=lambda item: (item.dts, item.pts)):
        for frame in _decode_packet(nvc, decoder, sample_to_annexb(movie, sample), sample.pts):
            if produced >= len(durations):
                raise VideoError("the decoder returned more frames than the container has")
            yield _frame_rgb(frame), durations[produced]
            produced += 1
    for frame in _flush_decoder(nvc, decoder):
        if produced >= len(durations):
            raise VideoError("the decoder returned more frames than the container has")
        yield _frame_rgb(frame), durations[produced]
        produced += 1


def _open_encoder(writer: HevcMp4Writer, movie: Movie, eye: int, qp: int):
    nvc = _nvc()
    durations = presentation_durations(movie.video.samples)
    total = sum(durations) or 1
    fps = len(durations) * movie.video.timescale / total
    encoder = _create_encoder(nvc, eye * 2, eye, fps, qp)
    extra = bytes(encoder.GetSequenceParams() or b"")
    if extra:
        writer.set_hvcc(hevc_hvcc(annexb_nals(extra)))
    return encoder, []


def _create_encoder(nvc, width: int, height: int, fps: float, qp: int):
    return nvc.CreateEncoder(
        int(width), int(height), "ABGR", True,
        codec="hevc", preset="P5", tuning_info="high_quality",
        rc="constqp", constqp=int(np.clip(qp, 1, 51)), bf=0,
        idrperiod=max(1, int(round(2 * fps))), repeatspspps=1,
        colorspace="bt709", fps=max(1, int(round(fps))),
    )


def _write_frame(encoder, writer: HevcMp4Writer, pending: list[int], frame: np.ndarray, duration: int) -> None:
    pending.append(max(1, int(duration)))
    for packet in encoder.Encode(rgb_to_abgr(frame)):
        _take_packet(writer, pending, packet)


def _flush_encoder(encoder, writer: HevcMp4Writer, pending: list[int]) -> None:
    for packet in encoder.EndEncode():
        _take_packet(writer, pending, packet)


def _take_packet(writer: HevcMp4Writer, pending: list[int], packet) -> None:
    if not pending:
        raise VideoError("the encoder returned a frame that was not submitted")
    payload, sync = annexb_to_sample(bytes(packet["data"]))
    writer.add_video(payload, pending.pop(0), sync)


def _decode_packet(nvc, decoder, payload: bytes, pts: int):
    if not payload:
        return []
    buffer = ctypes.create_string_buffer(payload)
    packet = nvc.PacketData()
    packet.bsl = len(payload)
    packet.bsl_data = ctypes.addressof(buffer)
    packet.pts = int(pts)
    return list(decoder.Decode(packet))


def _flush_decoder(nvc, decoder):
    packet = nvc.PacketData()
    packet.decode_flag = int(nvc.VideoPacketFlag.ENDOFSTREAM)
    return list(decoder.Decode(packet))


def _frame_rgb(frame) -> np.ndarray:
    view = frame.cuda()[0]

    class _View:
        pass

    wrapped = _View()
    wrapped.__cuda_array_interface__ = view.__cuda_array_interface__
    import torch

    rgb = torch.as_tensor(wrapped, device="cuda").contiguous().cpu().numpy()
    if rgb.ndim == 2:
        from .color import nv12_to_rgb

        height = rgb.shape[0] * 2 // 3
        return nv12_to_rgb(rgb, height, rgb.shape[1])
    return np.ascontiguousarray(rgb)


def _nvc():
    try:
        import PyNvVideoCodec as nvc
    except ImportError as exc:
        raise VideoError("PyNvVideoCodec is required: pip install PyNvVideoCodec") from exc
    return nvc


# Re-exported so callers can tell an empty matte from a failed measurement.
__all__ = ["VideoError", "convert_video", "first_frame", "transcode_rgb"]
