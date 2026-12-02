"""Steady video matte helpers. No models required."""

from __future__ import annotations

import numpy as np
import pytest

from vr180conv import video_matting as vm


def test_seed_keeps_the_body_and_a_separate_hand_but_not_a_speck():
    alpha = np.zeros((100, 100), np.float32)
    alpha[10:90, 20:50] = 1.0  # body
    alpha[40:55, 70:82] = 1.0  # a piece 7.5 % of the body: below SEED_SHARE, left out
    alpha[5:7, 95:97] = 1.0  # a speck
    seed = vm.seed_mask(alpha)
    assert seed[50, 30] and not seed[6, 96] and not seed[45, 75]
    alpha[30:70, 60:90] = 1.0  # an arm big enough to keep
    assert vm.seed_mask(alpha)[50, 75]


def test_gate_keeps_the_soft_edge_inside_the_subject_and_drops_a_passer_by():
    alpha = np.zeros((200, 200), np.float32)
    alpha[20:180, 40:100] = 1.0
    alpha[20:180, 100:103] = 0.5  # soft hair edge just outside SAM 2's tight region
    alpha[60:140, 160:190] = 1.0  # a passer-by
    region = np.zeros((200, 200), bool)
    region[20:180, 40:100] = True
    gated = vm.gate(alpha, region)
    assert gated[100, 101] == pytest.approx(0.5)
    assert gated[100, 175] == 0.0
    assert gated[100, 70] == 1.0


def test_gate_falls_back_when_the_track_is_lost():
    alpha = np.zeros((100, 100), np.float32)
    alpha[10:90, 20:60] = 1.0
    lost = np.zeros((100, 100), bool)
    lost[10:15, 20:25] = True
    assert vm.gate(alpha, lost)[50, 40] == 1.0
    assert np.array_equal(vm.gate(alpha, None), alpha)


def _scene(shift: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    import cv2

    texture = cv2.resize(rng.uniform(0, 255, (40, 40)).astype(np.float32), (200, 200), interpolation=cv2.INTER_CUBIC)
    gray = np.clip(np.roll(texture, shift, axis=1), 0, 255).astype(np.uint8)
    alpha = np.zeros((200, 200), np.float32)
    alpha[40:160, 60 + shift:120 + shift] = 1.0
    alpha[40:160, 120 + shift:126 + shift] = 0.5
    return gray, alpha


def test_steady_edges_smooths_a_shimmer_but_keeps_real_motion():
    gray0, alpha0 = _scene(0)
    gray1, alpha1 = _scene(3)
    shimmer = alpha1.copy()
    shimmer[40:160, 123:129] = 0.6  # the hair edge flickers 0.5 -> 0.6
    out = vm.steady_edges(shimmer, alpha0, gray1, gray0)
    assert out[100, 126] == pytest.approx(0.55, abs=0.03)
    grown = alpha1.copy()
    grown[40:160, 129:140] = 1.0  # an arm comes out: a big change stays
    assert vm.steady_edges(grown, alpha0, gray1, gray0)[100, 135] == 1.0


def test_frame_store_numbers_each_shot_from_zero(tmp_path):
    store = vm.FrameStore()
    try:
        for index in (3, 4, 7):
            store.add(index, np.full((20, 30, 3), index * 10, np.uint8))
        folder = store.shot_folder([4, 7])
        assert sorted(p.name for p in folder.iterdir()) == ["000000.jpg", "000001.jpg"]
        assert store.gray(7).shape == (20, 30)
    finally:
        store.close()
