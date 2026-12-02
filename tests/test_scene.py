import numpy as np
import pytest

from vr180conv import geometry, scene
from vr180conv.measure import Face

H, W = 120, 90
FOV = (40.0, 52.0)
FACE = Face(
    x=20.0, y=20.0, w=50.0, h=70.0, eye_r=(33.0, 45.0), eye_l=(57.0, 45.0), score=0.9,
    nose=(45.0, 58.0), mouth_r=(36.0, 70.0), mouth_l=(54.0, 70.0),
)


def _geometry(distance: float) -> geometry.Geometry:
    """A flat surface facing the camera, `distance` metres away."""
    f = W / (2 * np.tan(np.radians(FOV[0]) / 2))
    jj, ii = np.meshgrid(np.arange(W) + 0.5 - W / 2, np.arange(H) + 0.5 - H / 2)
    z = np.full((H, W), distance)
    return geometry.Geometry(np.stack([jj / f * z, ii / f * z, z], -1).astype(np.float32), FOV)


def _eye_mouth(points: np.ndarray) -> float:
    at = lambda p: points[int(round(p[1])), int(round(p[0]))]  # noqa: E731
    eyes = (at(FACE.eye_r) + at(FACE.eye_l)) / 2
    mouth = (at(FACE.mouth_r) + at(FACE.mouth_l)) / 2
    return float(np.linalg.norm(eyes - mouth))


def _inputs():
    image = np.zeros((H, W, 3), np.uint8)
    alpha = np.ones((H, W), np.float32)
    return image, alpha


@pytest.mark.parametrize("distance", [0.8, 2.5])
def test_a_face_gets_an_adults_size_and_keeps_the_photo(monkeypatch, distance):
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: FACE)
    image, alpha = _inputs()
    geom = _geometry(distance)
    raw = scene.build_subject(image, alpha, geom, life_size=False)
    sized = scene.build_subject(image, alpha, geom)
    assert raw.face_scale is None
    assert _eye_mouth(sized.points) == pytest.approx(scene.EYE_MOUTH_M, rel=0.03)
    factor = sized.face_scale.factor
    # One factor about the camera: every ray, and so the photo, is unchanged.
    assert np.allclose(sized.points, raw.points * factor, rtol=1e-4)
    assert np.allclose(sized.anchor, raw.anchor * factor, rtol=1e-4)
    assert np.array_equal(sized.texture, raw.texture)


def test_two_estimates_of_one_face_give_the_same_size(monkeypatch):
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: FACE)
    image, alpha = _inputs()
    near = scene.build_subject(image, alpha, _geometry(0.8))
    far = scene.build_subject(image, alpha, _geometry(2.5))
    assert np.allclose(near.points, far.points, rtol=1e-3)


def test_without_a_face_the_estimate_is_kept(monkeypatch):
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: None)
    image, alpha = _inputs()
    geom = _geometry(1.5)
    sub = scene.build_subject(image, alpha, geom)
    assert sub.face_scale is None and np.allclose(sub.points[..., 2], 1.5)


def test_a_mouth_off_the_subject_gives_no_scale(monkeypatch):
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: FACE)
    image, alpha = _inputs()
    alpha[60:] = 0.0
    assert scene.face_scale(_geometry(1.5).points, image, alpha) is None


def test_a_profile_is_measured_on_the_side_that_shows(monkeypatch):
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: FACE)
    image, alpha = _inputs()
    points = _geometry(1.5).points
    whole = scene.face_scale(points, image, alpha)
    alpha[40:51, 52:63] = 0.0  # the far eye falls beside the head
    side = scene.face_scale(points, image, alpha)
    at = lambda p: points[int(p[1]), int(p[0])]  # noqa: E731
    assert side.check is None and not side.doubtful
    assert side.factor == pytest.approx(
        scene.EYE_MOUTH_M / np.linalg.norm(at(FACE.eye_r) - at(FACE.mouth_r)), rel=0.03,
    )
    assert side.factor == pytest.approx(whole.factor, rel=0.05)


def test_eyes_that_disagree_with_the_mouth_are_marked_doubtful(monkeypatch):
    monkeypatch.setattr("vr180conv.measure.detect_face", lambda image: FACE)
    image, alpha = _inputs()
    points = _geometry(1.5).points.copy()
    # One eye's depth lands on something far behind the face.
    points[40:51, 52:63] *= 1.3
    found = scene.face_scale(points, image, alpha)
    assert found is not None and found.doubtful
