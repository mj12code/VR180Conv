"""Match a photo to the reference VR180 image: choose the distance and the angle
below eye level so that the subject's face looks as big and as low as in the
reference. The reference values are fixed constants, so no image file is needed."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .measure import Measurement, NoFaceError, measure_sbs
from .pipeline import Analysis, ConvertParams, convert, load_image

# Measured once on a reference VR180 photo; the image itself is not needed at run time.
REFERENCE_FACE_HEIGHT_DEG = 26.205927530924477
"""Apparent height of the face in the reference image, in degrees."""
REFERENCE_FACE_LAT_DEG = -5.397956848144522
"""Height of the face centre in the reference image (negative = below eye level)."""
REFERENCE_DISTANCE_M = 0.42042887237278825
"""Horizontal distance to the face implied by the reference's stereo disparity (for display)."""

MATCH_OUTPUT = "2160x1080"
"""Output size used for matching. The measured angles do not depend on it."""
ITERATIONS = 4


def measure_reference(path: str | Path) -> Measurement:
    """Measure any reference image, e.g. to regenerate the constants above."""
    return measure_sbs(load_image(path))


def _measure(analysis: Analysis, params: ConvertParams) -> Measurement:
    return measure_sbs(convert(analysis, params).sbs)


def match_to_reference(
    analysis: Analysis,
    base: ConvertParams | None = None,
    target_height_deg: float = REFERENCE_FACE_HEIGHT_DEG,
    target_lat_deg: float = REFERENCE_FACE_LAT_DEG,
) -> tuple[ConvertParams, Measurement]:
    """Iteratively adjust distance and lat until the face matches the target.

    Raises `NoFaceError` if the face cannot be found in a rendered view."""
    params = base or ConvertParams(output=MATCH_OUTPUT)
    for _ in range(ITERATIONS):
        m = _measure(analysis, params)
        params = replace(
            params,
            distance=params.distance * m.face_height_deg / target_height_deg,
            lat=params.lat + (target_lat_deg - m.face_lat_deg),
        )
    return params, _measure(analysis, params)


def match_or_none(
    analysis: Analysis,
    base: ConvertParams | None = None,
    target_height_deg: float = REFERENCE_FACE_HEIGHT_DEG,
    target_lat_deg: float = REFERENCE_FACE_LAT_DEG,
) -> tuple[ConvertParams, Measurement] | None:
    """Like `match_to_reference`, but returns None when no face is found."""
    try:
        return match_to_reference(analysis, base, target_height_deg, target_lat_deg)
    except NoFaceError:
        return None
