import numpy as np
import pytest

from vr180conv import export, render, scene
from vr180conv.geometry import Geometry
from vr180conv.pipeline import IPD_M, OUTPUT_SIZES, Analysis, ConvertParams, convert, parallax_yaw_deg


def make_subject(z_of, size=(120, 90), fov=(40.0, 30.0)) -> scene.Subject:
    """A subject filling the photo, with depth `z_of(row, col)` metres."""
    h, w = size
    f = w / (2 * np.tan(np.radians(fov[0]) / 2))
    jj, ii = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
    z = z_of(ii, jj).astype(np.float32)
    points = np.stack([jj / f * z, ii / f * z, z], -1).astype(np.float32)
    rng = np.random.default_rng(0)
    texture = np.dstack([rng.integers(0, 255, (h, w, 3), dtype=np.uint8), np.full((h, w), 255, np.uint8)])
    return scene.Subject(points, texture, np.array([0.0, 0.0, 2.0], np.float32), fov)


def flat(value):
    return lambda i, j: np.full(i.shape, value)


def test_depth_shade_matches_the_depth_panel_and_lights_a_slope():
    """The shade is the depth panel's pixels, lit so a sideways slope is not flat."""
    sub = make_subject(lambda i, j: (2.0 + 0.5 * j / max(j.max(), 1)).astype(np.float32))
    sub.texture[:4, :4, 3] = 0
    shade = render.depth_shade(sub, background=(4, 5, 6))
    assert shade.shape == sub.points.shape[:2] + (3,)
    assert tuple(shade[0, 0]) == (4, 5, 6)
    left = shade[20:-20, 10:30].astype(int).mean()
    right = shade[20:-20, -30:-10].astype(int).mean()
    assert abs(left - right) > 8


def test_anaglyph_preview_drops_the_empty_rows():
    """The preview keeps the full width and loses the blank rows above and below."""
    bg = (90, 107, 124)
    left = np.full((100, 80, 3), bg, np.uint8)
    right = left.copy()
    left[60:80, 30:50] = (200, 30, 40)
    right[60:80, 30:50] = (40, 180, 180)
    out = export.anaglyph(left, right, background=bg)
    assert out.shape[1] == 80
    assert out.shape[0] < 40
    assert out[..., 0].max() == 200
    assert export.anaglyph(left, right).shape == (100, 80, 3)


def test_fit_in_frame_matches_the_depth_panel():
    """A small portrait is scaled up to the depth image's shape, not stretched."""
    src = np.zeros((40, 20, 3), np.uint8)
    src[8:32, 4:16] = (255, 0, 0)
    out = export.fit_in_frame(src, (120, 90), (10, 20, 30))
    assert out.shape == (120, 90, 3)
    assert tuple(out[0, 0]) == (10, 20, 30)
    assert out[..., 0].max() == 255
    red = np.nonzero(out[..., 0] == 255)
    assert red[0].max() - red[0].min() > red[1].max() - red[1].min()


def test_output_sizes():
    assert OUTPUT_SIZES == {"1440x720": 720, "2160x1080": 1080, "4320x2160": 2160}
    assert ConvertParams().output == "4320x2160"


def test_render_shape_and_dtype():
    sub = make_subject(flat(2.0))
    img = render.render_eye(sub, render.View(distance=0.5), 0.0, 200)
    assert img.shape == (200, 200, 3) and img.dtype == np.uint8
    assert img.max() > 0


def test_card_is_centred_and_black_outside():
    sub = make_subject(flat(2.0))
    img = render.render_eye(sub, render.View(distance=0.5, lat=0.0), 0.0, 200)
    cols = np.nonzero(img.max(axis=(0, 2)) > 0)[0]
    rows = np.nonzero(img.max(axis=(1, 2)) > 0)[0]
    assert abs((cols.min() + cols.max()) / 2 - 99.5) < 3
    assert abs((rows.min() + rows.max()) / 2 - 99.5) < 3
    assert img[0, 0].max() == 0


def latitudes(points):
    radius = np.linalg.norm(points, axis=1)
    return np.arcsin(np.clip(points[:, 1] / radius, -1.0, 1.0))


def longitudes(points):
    return np.arctan2(points[:, 0], points[:, 2])


def _centre_disparity(lat_deg: float, distance: float = 0.6) -> float:
    sub = make_subject(flat(2.0), size=(81, 81))
    view = render.View(distance=distance, lat=lat_deg)
    left = render.eye_points(sub, view, -IPD_M / 2)
    right = render.eye_points(sub, view, IPD_M / 2)
    i = 40 * 81 + 40
    return float(np.degrees(longitudes(left)[i] - longitudes(right)[i]))


def test_off_horizon_points_shift_inward_like_a_real_lens():
    """A real lens records longitude against the forward distance, not the slant range.

    Above the horizon the two eyes must sit farther apart in the picture, or the
    headset reads the same face as farther away and therefore larger."""
    level = _centre_disparity(0.0)
    raised = _centre_disparity(40.0)
    expect = 2 * np.degrees(np.arctan((IPD_M / 2) / 0.6))
    assert level == pytest.approx(expect, abs=0.15)
    assert raised > level + 1.0
    assert raised * np.cos(np.radians(40.0)) == pytest.approx(level, rel=0.05)


def test_flat_subject_keeps_its_shape_in_both_eyes():
    """A flat subject shifts in longitude only; both eyes share its latitude."""
    sub = make_subject(flat(2.0))
    view = render.View(distance=0.5)
    left = render.eye_points(sub, view, -IPD_M / 2)
    right = render.eye_points(sub, view, IPD_M / 2)
    assert np.allclose(latitudes(left), latitudes(right), atol=1e-5)
    assert (longitudes(left) - longitudes(right) > 0).all()


def test_centre_view_ignores_depth():
    """Depth moves points along the line of sight, so the middle of the eyes
    sees the photo exactly as taken however deep the subject is."""
    near = make_subject(lambda i, j: 1.8 + 0.002 * i)
    far = make_subject(lambda i, j: 1.8 + 0.2 + 0.0 * i)
    # same pixel grid, same photo rays: compare directions from the viewer
    view = render.View(distance=0.5)
    ndir = lambda s: (lambda q: q / np.linalg.norm(q, axis=1, keepdims=True))(render.eye_points(s, view, 0.0))
    a, b = ndir(near), ndir(far)
    assert np.allclose(a[:, [0, 1]] / a[:, 2:], b[:, [0, 1]] / b[:, 2:], atol=1e-3)


def test_nearer_points_have_larger_disparity():
    sub = make_subject(lambda i, j: 2.0 - 0.001 * j)
    view = render.View(distance=0.5)
    left = render.eye_points(sub, view, -IPD_M / 2)
    right = render.eye_points(sub, view, IPD_M / 2)
    ang = lambda p: np.arctan2(p[:, 0], p[:, 2])
    disparity = ang(left) - ang(right)
    w = sub.texture.shape[1]
    assert disparity[w - 1] > disparity[0]  # depth falls with the column: the last one is nearest
    assert (disparity > 0).all()


def test_relief_zero_is_flat():
    """With no relief, photo depth does not change the disparity."""
    varied = make_subject(lambda i, j: 2.0 + 0.003 * j)
    flat_sub = make_subject(flat(2.0))
    view = render.View(distance=0.5, relief=0.0)
    sep = lambda s: longitudes(render.eye_points(s, view, -IPD_M / 2)) - longitudes(render.eye_points(s, view, IPD_M / 2))
    assert np.allclose(sep(varied), sep(flat_sub), atol=1e-5)


def test_depth_does_not_change_latitude_between_the_eyes():
    """A closer chin stays at the photo's height in both eyes."""
    sub = make_subject(lambda i, j: 1.5 + 0.01 * i)
    view = render.View(distance=0.45)
    left = render.eye_points(sub, view, -IPD_M / 2)
    right = render.eye_points(sub, view, IPD_M / 2)
    centre = render.eye_points(sub, view, 0.0)
    assert np.allclose(latitudes(left), latitudes(centre), atol=1e-5)
    assert np.allclose(latitudes(right), latitudes(centre), atol=1e-5)


def test_face_interior_is_not_treated_as_a_depth_step():
    h, w = 20, 30
    sub = make_subject(lambda i, j: np.where(j < 0, 1.5, 2.2), (h, w))
    tri = render._triangles(sub.texture[..., 3] > 4)
    step = render._steps(sub, tri)
    mask = np.ones((h, w), bool)
    assert step.any()
    assert not render._outside_face(step, tri, mask).any()


def test_hand_below_the_chin_keeps_its_depth_steps(monkeypatch):
    """Only the face box is left out of the step repaint, not a hand held under it."""
    from vr180conv.measure import Face

    h, w = 120, 90
    face = Face(x=25.0, y=10.0, w=40.0, h=50.0, eye_r=(35.0, 30.0), eye_l=(55.0, 30.0), score=0.9)
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: face)
    # A near finger edge (column 45) in front of far hair, below the chin and inside the face.
    sub = make_subject(lambda i, j: np.where(j < 0, 1.3, 1.42), (h, w))
    mask = render.face_mask(sub.texture)
    assert mask[10:60, 25:65].all() and not mask[60:].any() and not mask[:, 66:].any()
    tri = render._triangles(sub.texture[..., 3] > 4)
    kept = render._outside_face(render._steps(sub, tri), tri, mask)
    rows = tri[kept] // w
    assert ((rows >= 61) & (rows <= 76)).all(axis=1).any()
    assert not ((rows > 11) & (rows < 58)).all(axis=1).any()


def test_steps_detect_jumps_not_slopes():
    h, w = 40, 60
    sloped = make_subject(lambda i, j: 2.0 + 0.0005 * j, (h, w))
    tri = render._triangles(sloped.texture[..., 3] > 4)
    assert not render._steps(sloped, tri).any()
    stepped = make_subject(lambda i, j: np.where(j < 0, 1.8, 2.1), (h, w))
    tri = render._triangles(stepped.texture[..., 3] > 4)
    marked = render._steps(stepped, tri)
    assert marked.any() and marked.mean() < 0.1


def test_step_edge_is_not_stretched():
    """An eye looking past a near surface sees the far side's colour in the gap."""
    h, w = 80, 100
    sub = make_subject(lambda i, j: np.where(j < 0, 1.7, 2.1), (h, w), fov=(30.0, 24.0))
    sub.texture[:, : w // 2, :3] = (255, 0, 0)
    sub.texture[:, w // 2 :, :3] = (0, 0, 255)
    img = render.render_eye(sub, render.View(distance=0.5, relief=1.0), IPD_M / 2, 300).astype(int)
    covered = img.max(axis=2) > 40
    assert covered.any()
    red, blue = img[..., 0] - img[..., 2] > 150, img[..., 2] - img[..., 0] > 150
    purple = covered & ~red & ~blue
    # The seam is a couple of pixels of blur, not a stretched blend of the two colours.
    assert purple.sum() < 0.04 * covered.sum()


def test_convert_returns_both_eyes():
    sub = make_subject(lambda i, j: 2.0 + 0.001 * j)
    a = Analysis(np.zeros((90, 120, 3), np.uint8), np.ones((90, 120), np.float32), None, sub)
    res = convert(a, ConvertParams(output="1440x720"))
    assert res.sbs.shape == (720, 1440, 3)
    assert not np.array_equal(res.left_eye, res.right_eye)
    assert res.info["output_size"] == (1440, 720)


def test_view_target_position():
    """The anchor appears at the requested angle below eye level."""
    sub = make_subject(flat(2.0))
    view = render.View(distance=0.5, lat=-10.0)
    q = render.eye_points(sub, view, 0.0)
    centre = q[(sub.texture.shape[0] // 2) * sub.texture.shape[1] + sub.texture.shape[1] // 2]
    lat = np.degrees(np.arcsin(centre[1] / np.linalg.norm(centre)))
    assert lat == pytest.approx(-10.0, abs=1.0)


def test_background_colour_fills_outside_the_subject():
    sub = make_subject(flat(2.0))
    img = render.render_eye(sub, render.View(distance=0.5), 0.0, 200, background=(0, 177, 64))
    assert tuple(img[0, 0]) == (0, 177, 64)
    assert tuple(img[100, 100]) != (0, 177, 64)


def test_black_background_matches_default():
    sub = make_subject(lambda i, j: 2.0 + 0.001 * j)
    view = render.View(distance=0.5)
    assert np.array_equal(render.render_eye(sub, view, 0.03, 200), render.render_eye(sub, view, 0.03, 200, background=(0, 0, 0)))


def test_parallax_yaw_is_the_eye_offset_at_that_distance():
    distance = 0.445
    assert parallax_yaw_deg(distance) == pytest.approx(
        np.degrees(np.arctan((IPD_M / 2) / distance))
    )
    assert parallax_yaw_deg(0.2) > parallax_yaw_deg(2.0)


def test_near_outlier_does_not_stretch_the_preview_tall():
    """A vertex pulled up to the camera must not turn the frame into a sliver."""
    h, w = 40, 60

    def z_of(i, j):
        z = np.full(i.shape, 2.0, np.float32)
        z[0, w // 2] = 0.2
        return z

    sub = make_subject(z_of, (h, w), fov=(40.0, 30.0))
    plain = make_subject(flat(2.0), (h, w), fov=(40.0, 30.0))
    view = render.View(distance=0.5)
    outlier = render.render_turned(sub, view, 4.0, size=160)
    normal = render.render_turned(plain, view, 4.0, size=160)
    assert outlier.shade_left.shape[1] > outlier.shade_left.shape[0]
    assert outlier.shade_left.shape == normal.shade_left.shape


def _red_column(image: np.ndarray) -> float:
    cols = np.nonzero(image[..., 0] > 200)[1]
    assert cols.size > 5
    return float(cols.mean())


def test_yaw_eye_is_square_and_ignores_placement_longitude():
    sub = make_subject(flat(2.0), size=(36, 48))
    view = render.View(distance=0.5, lat=-8.0, lon=25.0)
    left = render.render_yaw_eye(sub, view, 0.0, 48, supersample=1)
    right = render.render_yaw_eye(sub, view, 0.0, 48, supersample=1)
    assert left.shape == (48, 48, 3) and left.dtype == np.uint8 and left.max() > 0
    assert np.array_equal(left, right)
    centered = render.render_yaw_eye(sub, render.View(distance=0.5, lat=-8.0), 0.0, 48, supersample=1)
    assert np.array_equal(left, centered)


def test_yaw_eye_moves_a_near_point_left():
    """A closer centre swings toward the viewer's left. The bump is smooth, so
    the depth-step fill does not repaint it with the surrounding colour."""
    h, w = 48, 64

    def z_of(i, j):
        return 2.0 - 0.45 * np.exp(-((i / 10.0) ** 2 + (j / 10.0) ** 2))

    sub = make_subject(z_of, (h, w), fov=(30.0, 24.0))
    sub.texture[..., :3] = 20
    sub.texture[h // 2 - 4:h // 2 + 4, w // 2 - 4:w // 2 + 4, 0] = 255
    sub.texture[h // 2 - 4:h // 2 + 4, w // 2 - 4:w // 2 + 4, 1:] = 0
    sub.texture[..., 3] = 255
    view = render.View(distance=0.5, relief=1.0)
    front = render.render_yaw_eye(sub, view, 0.0, 96, supersample=1)
    turned = render.render_yaw_eye(sub, view, 30.0, 96, supersample=1)
    assert _red_column(turned) < _red_column(front) - 0.5


def _lon_lat(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    radius = np.linalg.norm(points, axis=1)
    lon = np.degrees(np.arctan2(points[:, 0], points[:, 2]))
    lat = np.degrees(np.arcsin(np.clip(points[:, 1] / np.maximum(radius, 1e-8), -1.0, 1.0)))
    return lon, lat


def test_unflattened_eyes_cross_a_near_point_more_than_a_far_one():
    """A closer point shifts further right in the left eye than a far point,
    and both eyes keep every point on the same latitude."""
    h, w = 48, 64

    def z_of(i, j):
        return np.where(i * i + j * j < 6 * 6, 1.6, 2.0)

    sub = make_subject(z_of, (h, w), fov=(30.0, 24.0))
    view = render.View(distance=0.5, relief=1.0)
    left = render.eye_points(sub, view, -IPD_M / 2)
    right = render.eye_points(sub, view, IPD_M / 2)
    dlon = (_lon_lat(right)[0] - _lon_lat(left)[0]).reshape(h, w)
    near = dlon[h // 2 - 2:h // 2 + 2, w // 2 - 2:w // 2 + 2].mean()
    far = dlon[h // 2 - 2:h // 2 + 2, w // 2 + 16:w // 2 + 20].mean()
    assert near < -0.2
    assert near < far - 0.2
    assert np.allclose(_lon_lat(left)[1], _lon_lat(right)[1], atol=1e-4)

    sub.texture[..., :3] = 40
    sub.texture[h // 2 - 4:h // 2 + 4, w // 2 - 4:w // 2 + 4, 0] = 255
    sub.texture[..., 3] = 255
    card = make_subject(flat(2.0), (h, w), fov=(30.0, 24.0))
    card.texture[:] = sub.texture
    drawn_l = render.render_eye(card, view, -IPD_M / 2, 120, supersample=1)
    drawn_r = render.render_eye(card, view, IPD_M / 2, 120, supersample=1)
    assert _red_column(drawn_l) > _red_column(drawn_r) + 0.5
    assert abs(_red_row(drawn_l) - _red_row(drawn_r)) < 1.0


def _red_row(image: np.ndarray) -> float:
    rows = np.nonzero(image[..., 0] > 200)[0]
    assert rows.size > 5
    return float(rows.mean())


def test_yaw_moves_a_near_point_left_and_keeps_the_anchor():
    """Positive yaw turns the face toward the viewer's left."""
    anchor = np.array([0.1, -0.2, 1.5])
    nose = np.array([[0.1, -0.2, 1.2]])
    left = render.yaw_about(nose, anchor, 30.0)
    right = render.yaw_about(nose, anchor, -30.0)
    assert left[0, 0] < anchor[0] - 1e-4
    assert right[0, 0] > anchor[0] + 1e-4
    assert left[0, 1] == pytest.approx(anchor[1])
    assert np.allclose(render.yaw_about(anchor.reshape(1, 3), anchor, 30.0), anchor, atol=1e-8)


def _channels_match(image: np.ndarray) -> bool:
    return np.array_equal(image[..., 0], image[..., 1]) and np.array_equal(image[..., 1], image[..., 2])


def test_turned_views_are_centered_previews():
    """Yaw 0 matches left with right. Placement longitude is not part of the preview."""
    sub = make_subject(flat(2.0), size=(40, 56))
    off = render.render_turned(sub, render.View(distance=0.5, lat=-8.0, lon=20.0), 0.0, size=64)
    centered = render.render_turned(sub, render.View(distance=0.5, lat=-8.0, lon=0.0), 0.0, size=64)
    views = (off.textured_left, off.textured_right, off.shade_left, off.shade_right)
    assert all(img.dtype == np.uint8 and img.shape[2] == 3 for img in views)
    assert all(16 <= max(img.shape[:2]) <= 64 for img in views)
    assert np.array_equal(off.textured_left, off.textured_right)
    assert np.array_equal(off.shade_left, off.shade_right)
    assert np.array_equal(off.shade_left, centered.shade_left)
    assert _channels_match(off.shade_left)
    lit = off.shade_left[..., 0] > 30
    assert lit.mean() > 0.05
    assert off.shade_left[lit, 0].mean() > 120
    assert tuple(off.shade_left[0, 0]) == (0, 0, 0)
    assert tuple(off.textured_left[0, 0]) == (0, 0, 0)


def test_turned_shade_changes_when_the_depth_is_asymmetric():
    sub = make_subject(lambda i, j: np.where(j < 0, 1.9, 2.2), size=(36, 48), fov=(50.0, 36.0))
    views = render.render_turned(sub, render.View(distance=0.5, relief=1.0), 25.0, size=64, background=(0, 177, 64))
    assert views.shade_left.shape == views.shade_right.shape
    assert not np.array_equal(views.shade_left, views.shade_right)
    assert not np.array_equal(views.textured_left, views.textured_right)
    assert tuple(views.shade_left[0, 0]) == (0, 177, 64)
    rgb = views.shade_left.astype(int)
    gray = (np.abs(rgb[..., 0] - rgb[..., 1]) <= 2) & (np.abs(rgb[..., 1] - rgb[..., 2]) <= 2) & (rgb[..., 0] > 30)
    assert gray.mean() > 0.05


def _ray(lat_deg, lon_deg):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.array([np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)])


def _looked_at_width(points):
    rad = np.linalg.norm(points, axis=1)
    lat = np.arcsin(np.clip(points[:, 1] / rad, -1, 1))
    lon = np.arctan2(points[:, 0], points[:, 2])
    return np.degrees(lon[1] - lon[0]) * np.cos(lat.mean())


def test_opening_latitude_does_not_narrow_the_width_you_look_at():
    photo_lat = 16.0
    edges = np.stack([_ray(photo_lat, -8.0), _ray(photo_lat, 8.0)])
    opened = render._widen_angles(edges, 3.0)
    photo_width = 16.0 * np.cos(np.radians(photo_lat))
    assert _looked_at_width(opened) == pytest.approx(3.0 * photo_width, rel=0.02)
    level = render._widen_angles(np.stack([_ray(0.0, -8.0), _ray(0.0, 8.0)]), 3.0)
    assert _looked_at_width(level) == pytest.approx(48.0, rel=0.02)


def test_opening_latitude_keeps_the_plane_depth():
    """A higher face stays at the plane's forward distance instead of looming."""
    forward = 0.4
    lat0 = 10.0
    radius = forward / np.cos(np.radians(lat0))
    opened = render._widen_angles((_ray(lat0, 0.0) * radius).reshape(1, 3), 3.0)[0]
    assert opened[2] == pytest.approx(forward, rel=0.01)
    assert np.linalg.norm(opened) > radius
    assert np.degrees(np.arcsin(opened[1] / np.linalg.norm(opened))) == pytest.approx(30.0, abs=0.1)


def _two_depths(i, j):
    return np.where(i < 0, 1.10, 1.80).astype(np.float32)


def _latitude_span(lat: np.ndarray) -> float:
    lo, hi = np.percentile(lat, [2, 98])
    return float(hi - lo)


def test_nearest_body_point_moves_along_its_ray(monkeypatch):
    """The front lands at 0.60 m on its ray, and the height matches life size there.

    Life size keeps each point's width and height and only changes z, so the
    angle is what that real size subtends at 0.60 m. The picture moves every
    point the same distance along its photo ray, so the back stays 0.70 m
    behind the front."""
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: None)
    sub = make_subject(_two_depths, size=(40, 30), fov=(40.0, 30.0))
    distance, lat, lon, scale, gain, origin, approach = render.frame_body(sub)
    assert approach == pytest.approx(0.50)
    assert scale == pytest.approx(1.0)
    z = sub.points[..., 2]
    photo_span = _latitude_span(render._latitudes(sub.points))
    z_life = np.maximum(z - (1.10 - render.NEAR_BODY_M), render.NEAR)
    life_span = _latitude_span(render._latitudes(sub.points, z_life))
    assert gain == pytest.approx(life_span / photo_span)
    assert gain < min(120.0 / 40.0, 135.0 / 30.0)
    view = render.View(distance, lat, lon, scale, 1.0, gain, origin, approach)
    placed = render.center_points(sub, view).reshape(sub.points.shape)
    assert placed[0, -1, 2] == pytest.approx(1.10 - 0.50, abs=1e-6)
    assert placed[-1, -1, 2] == pytest.approx(1.80 - 0.50, abs=1e-6)
    radius = np.linalg.norm(placed, axis=-1)
    placed_lat = np.degrees(np.arcsin(np.clip(placed[..., 1] / radius, -1.0, 1.0)))
    assert _latitude_span(placed_lat) == pytest.approx(life_span, abs=0.05)
    rays = render.center_points(
        sub, render.View(2.0 - approach, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, approach),
    ).reshape(sub.points.shape)
    for row in (0, -1):
        src = sub.points[row, -1]
        moved = rays[row, -1]
        assert moved[0] / moved[2] == pytest.approx(src[0] / src[2], rel=1e-5)
        assert moved[1] / moved[2] == pytest.approx(-src[1] / src[2], rel=1e-5)


def _bump(i, j):
    """A dome (a face) 0.10 m deep in front of a body 1.60 m away."""
    r2 = (i / 20.0) ** 2 + (j / 20.0) ** 2
    return (1.60 - 0.10 * np.clip(1.0 - r2, 0.0, 1.0)).astype(np.float32)


def _placed_bump(monkeypatch):
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: None)
    sub = make_subject(_bump, size=(120, 90), fov=(40.0, 30.0))
    sub.anchor = sub.points[60, 45].copy()
    distance, lat, lon, scale, gain, origin, approach = render.frame_body(sub)
    view = render.View(distance, lat, lon, scale, 1.0, gain, origin, approach)
    return sub, gain, render.center_points(sub, view).reshape(sub.points.shape)


def test_moving_along_rays_keeps_the_photo_picture(monkeypatch):
    """Seen from between the eyes, every point keeps its photo direction (before widening)."""
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: None)
    sub = make_subject(_bump, size=(120, 90), fov=(40.0, 30.0))
    sub.anchor = sub.points[60, 45].copy()
    _d, _lat, _lon, _s, _gain, _origin, approach = render.frame_body(sub)
    distance, lat, lon = render._posed_anchor(render._moved_anchor(sub.anchor, approach), 1.0, 0.0)
    view = render.View(distance, lat, lon, 1.0, 1.0, 1.0, 0.0, approach)
    placed = render.center_points(sub, view).reshape(sub.points.shape)
    src = sub.points
    assert np.allclose(placed[..., 0] / placed[..., 2], src[..., 0] / src[..., 2], atol=1e-5)
    assert np.allclose(placed[..., 1] / placed[..., 2], -src[..., 1] / src[..., 2], atol=1e-5)


def test_the_face_keeps_its_depth_in_metres(monkeypatch):
    """The dome is still 0.10 m deep after the move, not shrunk with the distance."""
    _sub, _gain, placed = _placed_bump(monkeypatch)
    depth = placed[..., 2].max() - placed[..., 2].min()
    assert depth == pytest.approx(0.10, abs=2e-3)


def test_each_part_sits_where_its_angle_was_opened_for(monkeypatch):
    """Angle times shown distance is the real size the life-size ruler gave that depth.

    The opening is measured on the body moved `approach` metres closer. A part
    at depth z is drawn at z - approach, so the size you see there is
    gain * (z - approach) / z of the real size. Scaling the distances instead
    would show every part at gain * near / z_near, too small behind the front."""
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: None)
    sub = make_subject(_two_depths, size=(40, 30), fov=(8.0, 8.0))
    sub.anchor = sub.points[5, 15].copy()
    distance, lat, lon, scale, gain, origin, approach = render.frame_body(sub)
    view = render.View(distance, lat, lon, scale, 1.0, gain, origin, approach)
    placed = render.center_points(sub, view).reshape(sub.points.shape)
    for row in (5, 35):
        left, right = placed[row, 10], placed[row, 20]
        angle = np.arccos(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))
        seen = angle * np.linalg.norm((left + right) / 2)
        real = np.linalg.norm(sub.points[row, 10] - sub.points[row, 20])
        z = float(sub.points[row, 15, 2])
        assert seen / real == pytest.approx(gain * (z - approach) / z, rel=0.01)
    assert placed[35, 15, 2] - placed[5, 15, 2] == pytest.approx(0.70, abs=1e-4)


def test_throat_stays_at_eye_level_after_the_move(monkeypatch):
    """The throat stays at eye level after the ray move and the life-size opening."""
    h, w = 80, 60
    face_x, face_y, face_w, face_h = 22.0, 8.0, 16.0, 16.0

    class _Face:
        x, y, w, h = face_x, face_y, face_w, face_h

    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: _Face())
    sub = make_subject(flat(1.40), size=(h, w), fov=(36.0, 70.0))
    distance, lat, lon, scale, gain, origin, approach = render.frame_body(sub)
    view = render.View(distance, lat, lon, scale, 1.0, gain, origin, approach)
    placed = render.center_points(sub, view).reshape(h, w, 3)
    yy = int(round(face_y + face_h * (1.0 + render.THROAT_BELOW_CHIN)))
    xx = int(round(face_x + face_w / 2))
    window = placed[yy - 3:yy + 4, xx - 3:xx + 4].reshape(-1, 3)
    radius = np.linalg.norm(window, axis=1)
    throat_lat = np.degrees(np.arcsin(window[:, 1] / radius))
    assert float(np.median(throat_lat)) == pytest.approx(0.0, abs=0.05)


def test_requested_near_distance_moves_the_front(monkeypatch):
    """The distance control is the nearest point, not the derived head distance."""
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: None)
    sub = make_subject(_two_depths, size=(40, 30), fov=(40.0, 30.0))
    distance, lat, lon, scale, gain, origin, approach = render.frame_body(sub, near_m=0.40)
    assert approach == pytest.approx(0.70)
    view = render.View(distance, lat, lon, scale, 1.0, gain, origin, approach, 0.40, 1.10)
    placed = render.center_points(sub, view).reshape(sub.points.shape)
    assert placed[0, -1, 2] == pytest.approx(0.40, abs=1e-5)
    assert placed[-1, -1, 2] == pytest.approx(1.80 - 0.70, abs=1e-5)


def test_a_full_length_subject_gets_a_life_size_head(monkeypatch):
    """The opening is set by the head, so a head high in a full-length photo is life size.

    Seen size = the head's angle after opening times its distance after the
    move. Matching the whole body's height instead made the head small."""
    h, w = 240, 60
    face_x, face_y, face_w, face_h = 22.0, 20.0, 16.0, 16.0

    class _Face:
        x, y, w, h = face_x, face_y, face_w, face_h

    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: _Face())
    # A body filling about 40 degrees at 1.4 m, its face near the top, like a full-length photo.
    sub = make_subject(flat(1.4), size=(h, w), fov=(10.0, 40.0))
    distance, lat, lon, scale, gain, origin, approach = render.frame_body(sub)
    view = render.View(distance, lat, lon, scale, 1.0, gain, origin, approach)
    placed = render.center_points(sub, view).reshape(h, w, 3)
    cx = int(face_x + face_w / 2)
    top, bottom = placed[int(face_y), cx], placed[int(face_y + face_h), cx]
    angle = np.arccos(np.dot(top, bottom) / (np.linalg.norm(top) * np.linalg.norm(bottom)))
    seen = angle * np.linalg.norm((top + bottom) / 2)
    real = np.linalg.norm(sub.points[int(face_y), cx] - sub.points[int(face_y + face_h), cx])
    assert seen / real == pytest.approx(1.0, abs=0.04)


def test_closer_near_distance_makes_life_size_larger(monkeypatch):
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: None)
    sub = make_subject(_two_depths, size=(40, 30), fov=(40.0, 30.0))
    _d, _lat, _lon, _scale, near_gain, _origin, _approach = render.frame_body(sub, near_m=0.30)
    _d, _lat, _lon, _scale, far_gain, _origin, _approach = render.frame_body(sub, near_m=1.0)
    assert near_gain > far_gain


def test_requested_throat_latitude(monkeypatch):
    """The vertical angle is the throat, and a chosen value puts the throat there."""
    h, w = 80, 60
    face_x, face_y, face_w, face_h = 22.0, 8.0, 16.0, 16.0

    class _Face:
        x, y, w, h = face_x, face_y, face_w, face_h

    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: _Face())
    sub = make_subject(flat(1.40), size=(h, w), fov=(36.0, 70.0))
    distance, lat, lon, scale, gain, origin, approach = render.frame_body(sub, throat_deg=-12.0)
    view = render.View(distance, lat, lon, scale, 1.0, gain, origin, approach)
    placed = render.center_points(sub, view).reshape(h, w, 3)
    yy = int(round(face_y + face_h * (1.0 + render.THROAT_BELOW_CHIN)))
    xx = int(round(face_x + face_w / 2))
    window = placed[yy - 3:yy + 4, xx - 3:xx + 4].reshape(-1, 3)
    radius = np.linalg.norm(window, axis=1)
    throat_lat = np.degrees(np.arcsin(window[:, 1] / radius))
    assert float(np.median(throat_lat)) == pytest.approx(-12.0, abs=0.2)


def test_widening_keeps_the_throat_at_eye_level():
    """Angles open around the throat, so the image centre is no longer eye level."""
    origin = np.radians(12.0)
    opened = render._widen_angles(np.stack([_ray(12.0, 0.0), _ray(20.0, -6.0), _ray(20.0, 6.0)]), 3.0, origin)
    assert np.degrees(latitudes(opened)[0]) == pytest.approx(0.0, abs=0.05)
    assert np.degrees(latitudes(opened)[1]) == pytest.approx(24.0, abs=0.05)
    photo_width = 12.0 * np.cos(np.radians(20.0))
    assert _looked_at_width(opened[1:]) == pytest.approx(3.0 * photo_width, rel=0.02)


def test_disparity_follows_the_viewer_ipd():
    """The two eyes are drawn `ipd` apart, so the disparity at one distance scales with it."""
    from vr180conv.pipeline import check_ipd_mm

    sub = make_subject(flat(1.0), size=(40, 30))
    view = render.View(distance=0.6)

    def separation(ipd_mm):
        half = check_ipd_mm(ipd_mm) / 2000.0
        left = render.eye_points(sub, view, -half)
        right = render.eye_points(sub, view, half)
        lon = lambda q: np.arctan2(q[:, 0], q[:, 2])
        return float(np.median(lon(left) - lon(right)))

    assert separation(65.0) / separation(60.0) == pytest.approx(65.0 / 60.0, rel=0.01)
    assert parallax_yaw_deg(0.6, 0.065) > parallax_yaw_deg(0.6, 0.060)
    with pytest.raises(ValueError):
        check_ipd_mm(59.0)
    with pytest.raises(ValueError):
        check_ipd_mm(66.0)
