import cv2
import numpy as np
import pytest
from scipy.ndimage import binary_fill_holes

from vr180conv import edgematte, layers, render
from tests.test_render import make_subject

H, W = 80, 120
FOV = (40.0, 28.0)


def _step_depth(near: float = 1.7, far: float = 2.1, ramp: int = 0):
    """Depth `near` on the left, `far` on the right, with a linear ramp `ramp` px wide at column 0."""
    def z_of(i, j):
        if ramp == 0:
            return np.where(j < 0, near, far)
        t = np.clip((j + ramp / 2) / ramp, 0.0, 1.0)
        return near + (far - near) * t
    return z_of


def _cliffs(z_of, **kw):
    sub = make_subject(z_of, (H, W), FOV)
    solid = sub.texture[..., 3] >= layers.OPAQUE
    return sub, layers.find_cliffs(sub.points[..., 2], solid, layers.focal_px(W, FOV[0]), **kw)


def test_a_step_gives_a_near_and_a_far_side():
    _sub, c = _cliffs(_step_depth())
    assert not c.empty
    left, right = slice(None), slice(None)
    assert c.near[:, : W // 2 - 8].any() and not c.near[:, W // 2 + 8 :].any()
    assert c.far[:, W // 2 + 8 :].any() and not c.far[:, : W // 2 - 8].any()
    # Each surface is continued past the step as itself.
    row = H // 2
    assert np.allclose(c.z_near[row, W // 2 - 20 : W // 2 + 12], 1.7, atol=0.01)
    assert np.allclose(c.z_far[row, W // 2 - 12 : W // 2 + 20], 2.1, atol=0.01)


def test_pixels_in_the_ramp_take_the_depth_of_one_side():
    sub, c = _cliffs(_step_depth(ramp=5))
    row = H // 2
    ramp = sub.points[row, W // 2 - 2 : W // 2 + 3, 2]
    assert ((ramp > 1.8) & (ramp < 2.0)).any()  # the photo's depth has pixels of neither surface
    # No pixel of either surface is left in the middle of the step's height.
    slack = layers.FLYING_SHARE * 0.4 + 0.01
    assert np.all(np.abs(c.z_near[row, W // 2 - 10 : W // 2 + 10] - 1.7) < slack)
    assert np.all(np.abs(c.z_far[row, W // 2 - 10 : W // 2 + 10] - 2.1) < slack)


def test_a_slope_is_not_a_step():
    _sub, c = _cliffs(lambda i, j: 2.0 + 0.002 * j)
    assert c.empty


def test_a_step_smaller_than_one_output_pixel_of_parallax_is_not_split():
    _sub, c = _cliffs(_step_depth(1.700, 1.715))
    assert c.empty


def test_a_thin_far_strip_is_a_far_side_when_its_depth_is_clear():
    def z_of(i, j):
        return np.where(np.abs(j) < 3.0, 2.1, 1.7)  # a 6 px strip behind a near surface
    _sub, c = _cliffs(z_of)
    assert c.far[:, W // 2 - 1 : W // 2 + 1].all()
    assert np.allclose(c.z_far[:, W // 2 - 1 : W // 2 + 1], 2.1, atol=0.01)


def test_the_border_of_the_photo_is_not_a_step():
    # A step at the very edge has no far side in the photo.
    _sub, c = _cliffs(lambda i, j: np.where(j < W // 2 - 3, 1.7, 2.1))
    assert c.empty


def test_far_colour_comes_from_far_pixels_only():
    sub, c = _cliffs(_step_depth())
    sub.texture[:, : W // 2, :3] = (255, 0, 0)
    sub.texture[:, W // 2 :, :3] = (0, 0, 255)
    rgb = sub.texture[..., :3]
    solid = sub.texture[..., 3] >= layers.OPAQUE
    colour, shown = layers.extended_far_colour(rgb, solid, c, 12, layers.hard_matte(rgb, solid, c))
    under = colour[shown]
    assert len(under) > 0
    assert (under[:, 2] > 200).all() and (under[:, 0] < 60).all()


def test_split_is_cached_and_takes_the_hooks():
    sub = make_subject(_step_depth(), (H, W), FOV)
    first = layers.split_subject(sub.texture, sub.points, sub.fov[0])
    again = layers.split_subject(sub.texture, sub.points, sub.fov[0])
    assert first is again and first is not None
    flat = make_subject(lambda i, j: np.full(i.shape, 2.0), (H, W), FOV)
    assert layers.split_subject(flat.texture, flat.points, FOV[0]) is None


def _view_layers(sub, view=None):
    view = view or render.View(distance=0.5, relief=1.0)
    eyes = (-0.0315, 0.0315)
    return render.occlusion_layers(
        sub, lambda s: render.center_points(s, view), [lambda s, e=e: render.eye_points(s, view, e) for e in eyes],
    ), view


def test_the_base_shows_the_far_colour_under_the_near_edge_and_stays_behind_it():
    sub = make_subject(_step_depth(), (H, W), FOV)
    sub.texture[:, : W // 2, :3] = (255, 0, 0)
    sub.texture[:, W // 2 :, :3] = (0, 0, 255)
    layer, _view = _view_layers(sub)
    assert layer.near is not None
    row = H // 2
    base_rgb = layer.base.texture[row, :, :3]
    # Just inside the near side, the base is already the far colour.
    assert (base_rgb[W // 2 - 4] == (0, 0, 255)).all()
    # Away from the step the base is the photo.
    assert (base_rgb[5] == (255, 0, 0)).all() and (base_rgb[W - 5] == (0, 0, 255)).all()
    behind = layer.base.points[..., 2] - (layer.near.points[..., 2] + render.LAYER_LIFT_M)
    covered = layer.label == 1
    assert (behind[covered & (layer.near.texture[..., 3] > 0)] > 0).all()


def test_without_a_step_the_subject_is_drawn_as_it_is():
    sub = make_subject(lambda i, j: np.full(i.shape, 2.0), (H, W), FOV)
    layer, _view = _view_layers(sub)
    assert layer.near is None and layer.base is sub


def test_layers_leave_no_crack_between_them():
    sub = make_subject(_step_depth(), (H, W), FOV)
    sub.texture[:, : W // 2, :3] = (200, 120, 90)
    sub.texture[:, W // 2 :, :3] = (40, 60, 80)
    view = render.View(distance=0.5, relief=1.0)
    for eye in (-0.0315, 0.0315):
        a = render.render_eye(sub, view, eye, 300, background=(0, 255, 0)).astype(int)
        b = render.render_eye(sub, view, eye, 300, background=(255, 0, 255)).astype(int)
        solid = 1.0 - np.abs(a - b).sum(-1) / 765.0
        inside = cv2.erode(binary_fill_holes(solid > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        assert inside.sum() > 1000 and (solid[inside] > 0.9).all()


@pytest.mark.skipif(not edgematte.INPAINT_PATH.exists(), reason="big-lama.pt is not installed")
def test_lama_fills_a_hole_with_the_colour_around_it():
    rgb = np.full((96, 96, 3), (30, 120, 200), np.uint8)
    hole = np.zeros((96, 96), bool)
    hole[40:60, 40:60] = True
    out = edgematte.inpaint(rgb, hole)
    assert np.abs(out[hole].astype(int) - (30, 120, 200)).max() < 25
    assert (out[~hole] == rgb[~hole]).all()
    # Only the pixels asked for come back.
    needed = np.zeros_like(hole)
    needed[40:45, 40:60] = True
    part = edgematte.inpaint(rgb, hole, needed)
    assert (part[hole & ~needed] == rgb[hole & ~needed]).all()


def _vitmatte_present() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(edgematte.MATTE_REPO, "config.json", revision=edgematte.MATTE_REVISION), str)
    except Exception:
        return False


@pytest.mark.skipif(not _vitmatte_present(), reason="ViTMatte is not downloaded")
def test_vitmatte_follows_a_blurred_edge():
    image = np.zeros((128, 128, 3), np.uint8)
    ramp = np.clip((np.arange(128) - 56) / 16.0, 0.0, 1.0)
    image[:] = (255 * (1.0 - ramp))[None, :, None].astype(np.uint8)  # white to black over 16 px
    trimap = np.full((128, 128), 128, np.uint8)
    trimap[:, :48] = 255
    trimap[:, 80:] = 0
    alpha = edgematte.estimate_matte(image, trimap)
    row = alpha[64]
    assert row[:40].min() > 0.9 and row[88:].max() < 0.1
    assert row[56] > row[64] > row[72]


def test_the_features_hull_is_not_split(monkeypatch):
    from vr180conv.measure import Face

    face = Face(
        x=20.0, y=10.0, w=70.0, h=60.0, eye_r=(40.0, 30.0), eye_l=(70.0, 30.0), score=0.9,
        nose=(55.0, 45.0), mouth_r=(45.0, 55.0), mouth_l=(65.0, 55.0),
    )
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: face)
    sub = make_subject(_step_depth(), (H, W), FOV)
    z = sub.points[..., 2]
    mask = layers.feature_mask(sub.texture[..., :3], z)
    assert mask is not None and mask[30, 40] and mask[45, 55] and mask[55, 45]
    assert not mask[5, 5] and not mask[75, 100]
    solid = sub.texture[..., 3] >= layers.OPAQUE
    plain = layers.find_cliffs(z, solid, layers.focal_px(W, FOV[0]))
    guarded = layers.find_cliffs(z, solid, layers.focal_px(W, FOV[0]), protect=mask)
    assert plain.core[30:56, 55:65].any() and not guarded.core[30:56, 55:65].any()


def test_a_face_far_eye_behind_the_hull_depth_is_left_out(monkeypatch):
    from vr180conv.measure import Face

    face = Face(
        x=20.0, y=10.0, w=70.0, h=60.0, eye_r=(40.0, 30.0), eye_l=(70.0, 30.0), score=0.9,
        nose=(55.0, 45.0), mouth_r=(45.0, 55.0), mouth_l=(65.0, 55.0),
    )
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: face)
    # Hair 10 cm behind the face reaches under the far eye's corner.
    sub = make_subject(lambda i, j: np.where(j > 20, 1.85, 1.7), (H, W), FOV)
    mask = layers.feature_mask(sub.texture[..., :3], sub.points[..., 2])
    assert mask is not None and not mask[30, 85]


def test_a_steep_receding_surface_is_not_a_step():
    # 6 cm of depth per pixel at 2 m: a window changes by more than a step's allowance, yet it is one surface.
    _sub, c = _cliffs(lambda i, j: 2.0 + 0.06 * i)
    assert c.empty


def test_a_step_on_a_steep_surface_is_still_a_step():
    _sub, c = _cliffs(lambda i, j: 2.0 + 0.06 * i + np.where(j < 0, 0.0, 1.0))
    assert not c.empty and c.core[H // 2, W // 2 - 3 : W // 2 + 3].any()
