import numpy as np
import pytest

from vr180conv.video import shot_face_scale


def test_one_factor_covers_what_the_wobble_correction_left():
    # Frames estimated at 2.0, 1.0 and 1.25 times the steady size ask for factors in inverse proportion.
    steadied = np.array([0.5, 1.0, 0.8])
    lives = [0.6 * 0.5, 0.6 * 1.0, 0.6 * 0.8]
    assert shot_face_scale(lives, steadied) == pytest.approx(0.6)


def test_frames_without_a_face_are_left_out():
    assert shot_face_scale([None, 0.5, None, 0.7, 0.6], np.ones(5)) == pytest.approx(0.6)


def test_a_shot_without_a_face_keeps_its_size():
    assert shot_face_scale([None, None], np.ones(2)) == 1.0
