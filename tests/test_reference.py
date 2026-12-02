import json
from pathlib import Path

import pytest

import cli
from vr180conv import reference
from vr180conv.measure import Measurement, NoFaceError
from vr180conv.pipeline import ConvertParams

ROOT = Path(__file__).resolve().parent.parent


def fake_measurement(face_height_deg: float, face_lat_deg: float) -> Measurement:
    return Measurement(
        face_box_px=(0.0, 0.0, 1.0, 1.0), face_lon_deg=0.0, face_lat_deg=face_lat_deg,
        face_width_deg=0.0, face_height_deg=face_height_deg, eye_spacing_deg=0.0,
        face_disparity_deg=0.0, face_match_score=1.0, vergence_distance_m=0.4,
        background_disparity_deg=None,
    )


def test_match_converges_to_reference_values(monkeypatch):
    """The face height scales with 1/distance and the face sits `offset` above the
    requested lat, so the iteration must land on a distance and lat that reproduce
    the reference height and position."""
    offset = 3.0
    monkeypatch.setattr(
        reference, "_measure",
        lambda analysis, params: fake_measurement(13.1 / params.distance, params.lat + offset),
    )
    params, m = reference.match_to_reference(None, ConvertParams())
    assert params.distance == pytest.approx(13.1 / reference.REFERENCE_FACE_HEIGHT_DEG, rel=1e-6)
    assert params.lat == pytest.approx(reference.REFERENCE_FACE_LAT_DEG - offset, abs=1e-6)
    assert m.face_lat_deg == pytest.approx(reference.REFERENCE_FACE_LAT_DEG, abs=1e-6)


def test_no_face_falls_back_to_none(monkeypatch):
    def no_face(analysis, params):
        raise NoFaceError("no face found in the left eye")

    monkeypatch.setattr(reference, "_measure", no_face)
    assert reference.match_or_none(None) is None
    with pytest.raises(NoFaceError):
        reference.match_to_reference(None)


def test_cli_defaults_use_matching():
    args = cli.build_parser().parse_args(["photo.jpg"])
    assert args.output == "4320x2160"
    assert args.distance is None and args.lat is None
    assert args.reference is None and not args.no_match


def test_cli_rejects_conflicting_options():
    with pytest.raises(SystemExit):
        cli.main(["--no-match", "--reference", "ref.png", "photo.jpg"])
    with pytest.raises(SystemExit):
        cli.main(["--distance", "0.5", "--reference", "ref.png", "photo.jpg"])


def test_gui_helpers():
    import app

    assert app._snap(0.4324, app.DISTANCE_STEP, *app.DISTANCE_RANGE) == pytest.approx(0.432)
    assert app._snap(100.0, app.LAT_STEP, *app.LAT_RANGE) == pytest.approx(app.LAT_RANGE[1])
    auto = {"distance": 0.43, "lat": -2.0, "lon": 0.0, "scale": 0.4}
    assert not app._differs(0.43, -2.0, 0.0, 0.4, auto)
    assert app._differs(0.44, -2.0, 0.0, 0.4, auto)
    assert app._differs(0.43, -2.0, 0.0, 0.5, auto)
    assert not app._differs(0.44, -2.0, 0.0, 0.4, None)


def _slider_args(distance=0.6):
    import app

    label = "slate"
    return ("4320x2160", distance, 0.0, 0.0, 1.0, 1.0, 63.0, label, "#5A6B7D", 95)


def test_clicking_unchanged_sliders_does_not_convert(monkeypatch):
    import app

    def fail(*_args, **_kwargs):
        raise AssertionError("convert should not run")

    monkeypatch.setattr(app, "convert", fail)
    args = _slider_args()
    cache = {"path": "photo.jpg", "controls": app._controls(*args), "analysis": object()}
    result = app.run("photo.jpg", *args, cache)
    assert result[6] is cache
    assert result[0] == {"__type__": "update"}
    assert len(result) == 12


def test_a_changed_slider_still_reaches_conversion():
    import app

    args = list(_slider_args())
    cache = {"path": "photo.jpg", "controls": app._controls(*args), "analysis": object()}
    args[1] = 0.7
    with pytest.raises(AttributeError):
        app.run("photo.jpg", *args, cache)


def test_controls_lock_during_conversion_and_rematch_follows_the_placement():
    import app

    locked = app.lock_inputs()
    assert len(locked) == app.CONTROL_COUNT
    assert [item["interactive"] for item in locked] == [False] * app.CONTROL_COUNT

    auto = {"distance": 0.6, "lat": 0.0, "lon": 0.0, "scale": 1.0}
    same = app.unlock_inputs(0.6, 0.0, 0.0, 1.0, {"auto": auto})
    assert len(same) == app.CONTROL_COUNT
    assert same[-1]["interactive"] is False
    moved = app.unlock_inputs(0.8, 0.0, 0.0, 1.0, {"auto": auto})
    assert moved[-1]["interactive"] is True
    assert app.unlock_inputs(0.6, 0.0, 0.0, 1.0, None)[-1]["interactive"] is False

    demo = app.build_ui()
    fns = list(demo.fns.values())
    locks = [fn for fn in fns if fn.fn is app.lock_inputs]
    assert len(locks) == 6
    for lock in locks:
        assert len(lock.outputs) == app.CONTROL_COUNT
        workers = [fn for fn in fns if fn.trigger_after == lock._id]
        assert len(workers) == 1
        assert workers[0].fn in (app.run, app.rematch, app.open_input, app.export_video)
        enders = [fn for fn in fns if fn.trigger_after == workers[0]._id]
        assert {fn.fn for fn in enders} == {app.unlock_inputs}
        assert {fn.trigger_only_on_failure for fn in enders} == {False, True}
        shown = {getattr(block, "label", None) for block in workers[0].show_progress_on}
        assert "Distance (m, to the nearest point)" not in shown
        assert "Size (life-size = 1)" not in shown
        assert "VR180 side by side (left eye | right eye)" in shown
        if workers[0].fn is app.export_video:
            assert shown == {"VR180 side by side (left eye | right eye)"}


def _buttons(app, still, source):
    """Convert and Export video after a conversion, found by pairing unlock's results with its outputs."""
    demo = app.build_ui()
    unlock = next(fn for fn in demo.fns.values() if fn.fn is app.unlock_inputs)
    states = app.unlock_inputs(0.6, 0.0, 0.0, 1.0, None, still, source)
    by_label = {getattr(block, "value", None): state["interactive"] for block, state in zip(unlock.outputs, states)}
    others = [
        state["interactive"] for block, state in zip(unlock.outputs, states)
        if getattr(block, "value", None) not in ("Convert", "Export video", "Reset to the automatic placement")
    ]
    assert others == [True] * (app.CONTROL_COUNT - 3)
    return by_label["Convert"], by_label["Export video"]


def test_buttons_wait_for_an_input_and_video_export_waits_for_a_video(tmp_path: Path):
    import app

    demo = app.build_ui()
    buttons = {block.value: block for block in demo.blocks.values() if type(block).__name__ == "Button"}
    assert not buttons["Convert"].interactive and not buttons["Export video"].interactive
    assert buttons["Export video"].variant == buttons["Convert"].variant == "primary"

    photo = tmp_path / "photo.png"
    photo.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(32))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x20ftypisom" + bytes(32))
    frame = tmp_path / "clip.png"

    assert _buttons(app, None, None) == (False, False)
    assert _buttons(app, str(photo), str(photo)) == (True, False)
    assert _buttons(app, str(frame), str(clip)) == (True, True)
    assert _buttons(app, None, str(clip)) == (False, False)  # the video could not be read

    cleared = app.clear_input()
    assert cleared[0] is None and cleared[1]["visible"] is False and cleared[2]["open"] is False
    assert [item["interactive"] for item in cleared[3:]] == [False, False]


def test_video_settings_start_closed_and_buttons_sit_together():
    import app

    demo = app.build_ui()
    blocks = list(demo.blocks.values())
    video_settings = next(b for b in blocks if getattr(b, "label", None) == "Video settings")
    assert video_settings.visible is not False and video_settings.open is False
    def leaves(block):
        children = getattr(block, "children", None)
        return [leaf for child in children for leaf in leaves(child)] if children is not None else [block]

    assert {leaf.label for leaf in leaves(video_settings)} == {"Measure the placement for each shot", "Camera shake"}
    row = next(b for b in blocks if getattr(b, "elem_id", None) == "action-row")
    assert [leaf.value for leaf in leaves(row)] == ["Convert", "Export video"]

    opened = next(fn for fn in demo.fns.values() if fn.fn is app.open_input)
    assert opened.outputs[-1] is video_settings
    cleared = next(fn for fn in demo.fns.values() if fn.fn is app.clear_input)
    assert video_settings in cleared.outputs


def test_the_input_opens_the_video_settings_only_for_a_video(tmp_path: Path, monkeypatch):
    import app

    photo = tmp_path / "photo.png"
    photo.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(32))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x20ftypisom" + bytes(32))
    frame = tmp_path / "frame.png"
    monkeypatch.setattr(app, "run", lambda still, *args: (None,) * 12)
    monkeypatch.setattr(app, "_still_of", lambda path, lang="en": (str(frame) if path == str(clip) else str(path), None))
    args = _slider_args() + (None,)

    assert app.open_input(str(clip), *args)[-1]["open"] is True
    assert app.open_input(str(photo), *args)[-1]["open"] is False
    assert app.open_input(None, *args)[-1]["open"] is False


def test_rematch_converts_even_when_the_sliders_are_unchanged():
    import app

    args = _slider_args()
    cache = {"path": "photo.jpg", "controls": app._controls(*args), "analysis": object()}
    with pytest.raises(AttributeError):
        app.run("photo.jpg", *args, cache, force=True)
