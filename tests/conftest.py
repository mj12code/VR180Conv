import pytest

from vr180conv import layers


@pytest.fixture(autouse=True)
def no_models_for_the_edge(monkeypatch):
    """The tests draw with the model-free matte and far colour; the models are
    checked by their own test below, and on real photos by `tools/verify_vr180.py`."""
    monkeypatch.setattr(layers, "near_matte", layers.hard_matte)
    monkeypatch.setattr(layers, "far_colour", layers.extended_far_colour)
