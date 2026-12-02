"""Camera shake removal. No models required."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vr180conv import stabilize


def _project(bearings: np.ndarray, size, fov_x: float) -> np.ndarray:
    w, h = size
    f = w / (2 * math.tan(math.radians(fov_x) / 2))
    return np.column_stack([bearings[:, 0] / bearings[:, 2] * f + w / 2, bearings[:, 1] / bearings[:, 2] * f + h / 2])


def test_rotation_between_recovers_a_turn_and_ignores_a_moving_person():
    rng = np.random.default_rng(0)
    size, fov = (640, 360), 50.0
    pixels = np.column_stack([rng.uniform(20, 620, 200), rng.uniform(20, 340, 200)])
    f = size[0] / (2 * math.tan(math.radians(fov) / 2))
    before = np.column_stack([(pixels[:, 0] - 320) / f, (pixels[:, 1] - 180) / f, np.ones(200)])
    before /= np.linalg.norm(before, axis=1, keepdims=True)
    turn = Rotation.from_euler("yxz", [2.0, -1.0, 0.5], degrees=True).as_matrix()
    after = _project(before @ turn.T, size, fov)
    after[:40] += rng.uniform(15, 40, (40, 2))  # a passer-by moving on their own
    found = stabilize.rotation_between(pixels.astype(np.float32), after.astype(np.float32), size, fov)
    assert found is not None
    assert stabilize.angle_deg(found @ turn.T) < 0.05


def test_a_still_camera_stays_still_when_part_of_the_background_moves():
    """Hair or cloth beside the subject moving together must not read as a camera turn."""
    rng = np.random.default_rng(1)
    size, fov = (640, 360), 30.0
    still = np.column_stack([rng.uniform(20, 620, 120), rng.uniform(20, 340, 120)])
    after = still + rng.normal(0.0, 0.15, still.shape)
    # Most of the points sit on a cloth near one edge that swings 8 px as one piece,
    # as on no11: the still wall is spread across the frame but has fewer corners.
    cloth = slice(0, 70)
    still[cloth, 0] = rng.uniform(450, 630, 70)
    after[cloth] = still[cloth] + np.array([8.0, 1.0])
    found = stabilize.rotation_between(still.astype(np.float32), after.astype(np.float32), size, fov)
    assert found is not None
    assert stabilize.angle_deg(found) < 0.02


def test_shake_mode_keeps_a_pan_and_removes_the_jitter():
    fps, count = 24.0, 96
    pan = math.radians(0.5)  # 12 degrees per second
    jitter = [math.radians(0.6) * (1 if i % 2 else -1) for i in range(count)]
    yaw = [pan * i + jitter[i] for i in range(count)]
    rotations = [None] + [
        Rotation.from_euler("y", yaw[i] - yaw[i - 1]).as_matrix() for i in range(1, count)
    ]
    turns = stabilize.corrections(rotations, fps, "shake")
    world = [Rotation.from_euler("y", y - yaw[0]).as_matrix() for y in yaw]
    steadied = [Rotation.from_matrix(t @ w).as_euler("yxz")[0] for t, w in zip(turns, world)]
    steps = np.diff(steadied)
    assert np.allclose(steps, pan, atol=math.radians(0.05))


def test_full_mode_holds_the_first_direction_and_off_changes_nothing():
    rotations = [None] + [Rotation.from_euler("y", 1.0, degrees=True).as_matrix()] * 5
    full = stabilize.corrections(rotations, 24.0, "full")
    world = np.eye(3)
    for turn, rot in zip(full[1:], rotations[1:]):
        world = rot @ world
        assert stabilize.angle_deg(turn @ world) == pytest.approx(0.0, abs=1e-6)
    assert all(np.allclose(t, np.eye(3)) for t in stabilize.corrections(rotations, 24.0, "off"))
    with pytest.raises(ValueError):
        stabilize.corrections(rotations, 24.0, "wobble")


def test_tracker_follows_the_background_and_not_the_subject():
    rng = np.random.default_rng(3)
    base = (rng.uniform(0, 255, (90, 160)) > 128).astype(np.uint8) * 255
    import cv2

    texture = cv2.resize(base, (1280, 720), interpolation=cv2.INTER_NEAREST)
    texture = cv2.GaussianBlur(texture, (0, 0), 1.5)
    frame0 = np.dstack([texture] * 3)
    f = 1280 / (2 * math.tan(math.radians(30.0)))
    k = np.array([[f, 0, 640], [0, f, 360], [0, 0, 1]])
    turn = Rotation.from_euler("yx", [0.8, -0.3], degrees=True).as_matrix()
    frame1 = cv2.warpPerspective(frame0, k @ turn @ np.linalg.inv(k), (1280, 720))  # the camera turned
    alpha = np.zeros((720, 1280), np.float32)
    alpha[200:600, 500:800] = 1.0
    frame1[200:600, 500:800] = frame0[200:600, 500:800]  # the subject stayed where it was
    tracker = stabilize.Tracker()
    assert tracker.step(frame0, alpha) is None
    track = tracker.step(frame1, alpha)
    assert track is not None
    found = stabilize.rotation_between(*track, 60.0)
    assert stabilize.angle_deg(found @ turn.T) < 0.05


def test_turn_subject_turns_points_and_anchor():
    from vr180conv.scene import Subject

    points = np.zeros((2, 2, 3), np.float32)
    points[..., 2] = 2.0
    subject = Subject(points, np.zeros((2, 2, 4), np.uint8), np.array([0.0, 0.0, 2.0], np.float32), (40.0, 30.0))
    turn = Rotation.from_euler("y", 10, degrees=True).as_matrix()
    stabilize.turn_subject(subject, turn)
    assert np.allclose(subject.anchor, turn @ np.array([0.0, 0.0, 2.0]), atol=1e-6)
    assert np.allclose(subject.points[0, 0], subject.anchor, atol=1e-6)
