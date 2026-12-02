"""MP4 boxes, colour packing, and foreground framing. No models required."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import vr180conv.render as render
from vr180conv.color import nv12_to_rgb, rgb_to_abgr
from vr180conv.framing import (
    MIN_NEAR_M, FrameHold, blank_sbs, flow_frame, frame_gains, frame_signature, has_foreground, place_subject,
    pose_frame, scale_step,
    scale_corrections, shot_ids, shot_placement, steady_fov,
)
from vr180conv.mp4 import (
    FragmentedMp4,
    HevcMp4Writer,
    annexb_nals,
    hevc_hvcc,
    length_prefixed,
    open_movie,
    parse_mp4,
    sample_to_annexb,
)
from vr180conv.scene import Subject


def _subject(alpha_rows: slice | None = None) -> Subject:
    h, w = 40, 30
    fov = (40.0, 30.0)
    focal = w / (2 * np.tan(np.radians(fov[0]) / 2))
    jj, ii = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
    z = np.full((h, w), 1.4, np.float32)
    points = np.stack([jj / focal * z, ii / focal * z, z], -1).astype(np.float32)
    texture = np.zeros((h, w, 4), np.uint8)
    texture[..., :3] = 128
    texture[..., 3] = 255
    if alpha_rows is not None:
        texture[alpha_rows, :, 3] = 0
    return Subject(points, texture, np.array([0.0, 0.0, 1.4], np.float32), fov)


def test_face_placement_matches_frame_body(monkeypatch):
    class _Face:
        x, y, w, h = 8.0, 6.0, 10.0, 12.0

    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: _Face())
    subject = _subject()
    distance, lat, lon, scale, gain, origin, approach = render.frame_body(subject)
    placed = place_subject(subject)
    assert placed.kind == "face"
    assert placed.distance == pytest.approx(distance)
    assert placed.lat == pytest.approx(lat)
    assert placed.lon == pytest.approx(lon)
    assert placed.scale == pytest.approx(scale)
    assert placed.gain == pytest.approx(gain)
    assert placed.origin == pytest.approx(origin)
    assert placed.approach == pytest.approx(approach)


def test_blob_without_a_face_aims_its_vertical_centre(monkeypatch):
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: None)
    subject = _subject(alpha_rows=slice(0, 20))
    placed = place_subject(subject)
    assert placed.kind == "blob"
    assert placed.origin == pytest.approx(render._blob_center_photo_lat(subject))
    assert placed.origin < 0


def test_a_speck_is_not_a_foreground_and_the_blank_is_only_the_background():
    alpha = np.zeros((100, 100), np.float32)
    alpha[0, 0] = 1
    assert not has_foreground(alpha)
    alpha[10:40, 10:40] = 1
    assert has_foreground(alpha)
    image = blank_sbs(8, (1, 2, 3))
    assert image.shape == (8, 16, 3)
    assert np.all(image == (1, 2, 3))


def test_hold_repeats_one_or_two_gaps_and_waits_to_return():
    hold = FrameHold()
    blank = np.zeros((2, 2, 3), np.uint8)
    subject = np.full((2, 2, 3), 9, np.uint8)
    other = np.full((2, 2, 3), 4, np.uint8)

    assert np.all(hold.step(False, None, blank) == 0)
    assert np.all(hold.step(True, subject, blank) == 9)
    assert np.all(hold.step(False, None, blank) == 9)
    assert np.all(hold.step(False, None, blank) == 9)
    assert np.all(hold.step(False, None, blank) == 0)
    assert np.all(hold.step(True, other, blank) == 0)
    assert np.all(hold.step(True, other, blank) == 0)
    assert np.all(hold.step(True, other, blank) == 4)


def test_shots_split_at_cuts_and_long_gaps_not_at_short_ones():
    rng = np.random.default_rng(4)
    a = _textured(seed=1)
    b = _textured(seed=2)
    # The same scene drifting a little each frame, then a cut to another one.
    frames = [np.roll(a, i, axis=1) for i in range(12)] + [np.roll(b, i, axis=1) for i in range(12)]
    frames = [np.clip(f.astype(int) + rng.integers(-3, 4, f.shape), 0, 255).astype(np.uint8) for f in frames]
    signatures = [frame_signature(f) for f in frames]
    present = [True] * 24
    present[3] = False  # one empty frame: still the same shot
    present[16:19] = [False] * 3  # three empty frames: a new shot
    ids = shot_ids(signatures, present)
    assert ids[:12] == [0, 0, 0, None, 0, 0, 0, 0, 0, 0, 0, 0]
    assert ids[12:16] == [1, 1, 1, 1]
    assert ids[16:19] == [None] * 3
    assert ids[19:] == [2] * 5


def test_a_cut_between_shots_of_one_set_is_found():
    """Same colours, different framing: a colour histogram would miss this cut."""
    wide = _textured(seed=5)
    close = _zoomed(wide, 2.5)
    frames = [np.roll(wide, i, axis=1) for i in range(10)] + [np.roll(close, i, axis=1) for i in range(10)]
    assert shot_ids([frame_signature(f) for f in frames], [True] * 20) == [0] * 10 + [1] * 10


def _textured(size=(360, 480), seed=0) -> np.ndarray:
    import cv2

    rng = np.random.default_rng(seed)
    base = rng.uniform(0, 255, (size[0] // 8, size[1] // 8)).astype(np.float32)
    big = cv2.resize(base, (size[1], size[0]), interpolation=cv2.INTER_CUBIC)
    return np.dstack([np.clip(big, 0, 255).astype(np.uint8)] * 3)


def _zoomed(image: np.ndarray, factor: float) -> np.ndarray:
    import cv2

    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 0.0, factor)
    return cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def test_scale_step_keeps_a_body_that_really_comes_closer():
    """Image 5 % larger and depth 5 % smaller is real motion, not a scale change."""
    image = _textured()
    alpha = np.ones(image.shape[:2], np.float32)
    before = flow_frame(image, alpha, np.full(image.shape[:2], 2.0, np.float32))
    after = flow_frame(_zoomed(image, 1.05), alpha, np.full(image.shape[:2], 2.0 / 1.05, np.float32))
    assert scale_step(before, after) == pytest.approx(1.0, abs=0.01)


def test_scale_step_finds_a_depth_change_with_no_motion():
    image = _textured()
    alpha = np.ones(image.shape[:2], np.float32)
    before = flow_frame(image, alpha, np.full(image.shape[:2], 2.0, np.float32))
    after = flow_frame(image, alpha, np.full(image.shape[:2], 2.08, np.float32))
    assert scale_step(before, after) == pytest.approx(1.04, abs=0.005)


def test_scale_correction_undoes_a_wobble_and_leaves_real_motion():
    fps = 24.0
    rng = np.random.default_rng(2)
    wobble = np.exp(rng.normal(0.0, 0.03, 96))  # MoGe's scale, frame by frame
    steps = [None] + list(wobble[1:] / wobble[:-1])
    factors = scale_corrections(steps, fps)
    fixed = wobble * factors
    assert np.std(np.log(fixed)) < 0.25 * np.std(np.log(wobble))
    assert np.allclose(scale_corrections([None] + [1.0] * 95, fps), 1.0)


def test_steady_fov_drops_a_per_frame_guess_and_follows_a_zoom():
    rng = np.random.default_rng(1)
    noisy = list(30.0 + rng.normal(0.0, 1.4, 30))
    steady = steady_fov(list(range(0, 120, 4)), noisy, 120, 24.0)
    assert len(steady) == 120
    assert np.ptp(steady) < 1.2
    assert float(np.median(steady)) == pytest.approx(30.0, abs=0.6)
    zoom = list(np.linspace(40.0, 25.0, 30))
    followed = steady_fov(list(range(0, 120, 4)), zoom, 120, 24.0)
    assert followed[10] > followed[60] + 4.0 > followed[110] + 8.0


def test_one_shot_placement_keeps_each_frames_own_motion(monkeypatch):
    """Every frame shares the shift and opening; a frame that moved stays moved."""
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: None)
    frames = []
    for dy in (0.0, 0.0, 0.05):
        subject = _subject(alpha_rows=slice(0, 10))
        subject.points = subject.points + np.array([0.0, dy, 0.0], np.float32)
        subject.anchor = subject.anchor + np.array([0.0, dy, 0.0], np.float32)
        frames.append(subject)
    shot = shot_placement(frames, [False] * 3)
    assert shot.shift == pytest.approx(1.4 - render.NEAR_BODY_M, abs=1e-4)
    posed = [pose_frame(subject, shot) for subject in frames]
    assert len({p.gain for p in posed}) == 1
    assert posed[2].lat < posed[0].lat - 0.5
    for subject, placed in zip(frames, posed):
        view = render.View(
            placed.distance, placed.lat, placed.lon, placed.scale, 1.0,
            placed.gain, placed.origin, placed.approach, placed.near, placed.photo_near,
        )
        anchor_v = render._moved_anchor(subject.anchor, shot.shift)
        unwidened = replace(view, gain=1.0, origin=0.0)
        q = render.center_points(subject, unwidened)
        p = subject.points.reshape(-1, 3)
        assert np.allclose(q[:, 0] / q[:, 2], p[:, 0] / p[:, 2], atol=2e-3)
        assert anchor_v[2] == pytest.approx(1.4 - shot.shift, abs=1e-4)


def test_a_subject_walking_away_keeps_its_life_size(monkeypatch):
    """With one shift per shot, each frame opens for its own depth, so the seen size stays put."""
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: None)
    frames = []
    for factor in np.linspace(1.0, 1.4, 96):  # 4 s at 24 fps, like no12
        subject = _subject()
        # Narrow angles, so the opening is the depth ratio rather than an arctangent.
        subject.points[..., :2] *= np.float32(0.2)
        subject.points = subject.points * np.float32(factor)
        subject.anchor = subject.anchor * np.float32(factor)
        frames.append(subject)
    shot = shot_placement(frames, [False] * len(frames))
    gains = frame_gains(frames, shot, 24.0)
    own = [render._life_size_gain(s, shot.shift + shot.near, shot.near) for s in frames]
    assert np.allclose(gains, own, rtol=0.01)
    seen = [g * (float(s.anchor[2]) - shot.shift) / float(s.anchor[2]) for g, s in zip(gains, frames)]
    one = [shot.gain * (float(s.anchor[2]) - shot.shift) / float(s.anchor[2]) for s in frames]
    assert np.ptp(seen) < 0.07
    assert np.ptp(one) > 4 * np.ptp(seen)


def test_a_shot_never_brings_its_nearest_point_inside_the_floor(monkeypatch):
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: None)
    far = [_subject() for _ in range(4)]
    close = _subject()
    close.points = close.points * np.float32(0.5)
    close.anchor = close.anchor * np.float32(0.5)
    shot = shot_placement(far + [close], [False] * 5)
    assert 0.7 - shot.shift >= MIN_NEAR_M - 1e-6


def test_nv12_limited_black_and_white_and_abgr_packing():
    white = np.zeros((3, 2), np.uint8)
    white[:2] = 235
    white[2] = 128
    rgb = nv12_to_rgb(white, 2, 2)
    assert rgb.shape == (2, 2, 3)
    assert rgb[0, 0].tolist() == [255, 255, 255]
    black = white.copy()
    black[:2] = 16
    assert nv12_to_rgb(black, 2, 2)[0, 0].tolist() == [0, 0, 0]
    packed = rgb_to_abgr(np.array([[[9, 8, 7]]], np.uint8))
    assert packed[0, 0].tolist() == [9, 8, 7, 255]


def test_mp4_writes_mdat_before_moov_and_reads_back(tmp_path: Path):
    vps = bytes([64, 1]) + b"vps"
    sps = bytes([66, 1]) + b"sps"
    pps = bytes([68, 1]) + b"pps"
    idr = bytes([38, 1]) + b"frame-one"
    trailer = bytes([2, 1]) + b"frame-two"
    video = [length_prefixed([vps, sps, pps, idr]), length_prefixed([trailer])]
    audio_entry = (28).to_bytes(4, "big") + b"mp4a" + b"\x11" * 20
    path = tmp_path / "clip.mp4"
    writer = HevcMp4Writer(path, 64, 32, 30000)
    writer.start()
    writer.set_hvcc(hevc_hvcc([vps, sps, pps]))
    writer.add_video(video[0], 1001, True)
    writer.add_video(video[1], 1001, False)
    writer.add_audio(audio_entry, 48000, 0x55C4, [(b"aaaa", 1024), (b"bbbb", 2048)])
    writer.finish()

    raw = path.read_bytes()
    assert raw.find(b"mdat") < raw.find(b"moov")
    mdat = raw.find(b"mdat") - 4
    assert raw[mdat:mdat + 4] == b"\x00\x00\x00\x01"
    largesize = int.from_bytes(raw[mdat + 8:mdat + 16], "big")
    assert raw[mdat + largesize:mdat + largesize + 4] == (len(raw) - (mdat + largesize)).to_bytes(4, "big")
    assert raw[mdat + largesize + 4:mdat + largesize + 8] == b"moov"

    movie = parse_mp4(path)
    assert movie.video.codec == "hevc"
    assert movie.video.timescale == 30000
    assert [sample.duration for sample in movie.video.samples] == [1001, 1001]
    assert [sample.sync for sample in movie.video.samples] == [True, False]
    assert [movie.sample_bytes(sample) for sample in movie.video.samples] == video
    assert len(movie.audios) == 1
    assert movie.audios[0].timescale == 48000
    assert movie.audios[0].sample_entry == audio_entry
    assert [movie.sample_bytes(sample) for sample in movie.audios[0].samples] == [b"aaaa", b"bbbb"]
    assert [sample.duration for sample in movie.audios[0].samples] == [1024, 2048]
    annex = sample_to_annexb(movie, movie.video.samples[0])
    assert annexb_nals(annex)[:3] == [vps, sps, pps]


def test_fragmented_mp4_is_rejected(tmp_path: Path):
    path = tmp_path / "frag.mp4"
    moof = (8).to_bytes(4, "big") + b"moof"
    path.write_bytes((16).to_bytes(4, "big") + b"ftyp" + b"isom" + b"\x00" * 4 + moof)
    with pytest.raises(FragmentedMp4):
        parse_mp4(path)


def _encoder_available() -> bool:
    try:
        import PyNvVideoCodec as nvc

        nvc.CreateEncoder(256, 256, "ABGR", True, codec="hevc", preset="P5", rc="constqp", constqp=32, bf=0)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _encoder_available(), reason="NVENC is not available")
def test_hevc_roundtrip_of_two_solid_frames(tmp_path: Path):
    from vr180conv.video import transcode_rgb

    red = np.full((256, 256, 3), (220, 20, 20), np.uint8)
    green = np.full((256, 256, 3), (20, 200, 20), np.uint8)
    decoded = transcode_rgb([red, green], tmp_path / "solid.mp4")
    assert len(decoded) == 2
    assert decoded[0].shape == (256, 256, 3)
    assert decoded[0][..., 0].mean() > decoded[1][..., 0].mean()
    movie = open_movie(tmp_path / "solid.mp4")
    assert movie.video.codec == "hevc"
    assert len(movie.video.samples) == 2
