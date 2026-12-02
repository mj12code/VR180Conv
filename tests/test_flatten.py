import numpy as np

from vr180conv.flatten import direction_lonlat, project_rectilinear, rectilinear_directions


def test_forward_lens_looks_at_the_centre():
    x, y, z = rectilinear_directions(9, 9, 40, 30)
    lon, lat = direction_lonlat(x, y, z)
    assert abs(lon[4, 4]) < 1e-6
    assert abs(lat[4, 4]) < 1e-6
    assert lat[0, 4] > lat[8, 4]
    assert lon[4, 8] > lon[4, 0]


def test_aimed_lens_samples_that_direction():
    eye = np.zeros((180, 180, 3), np.uint8)
    # Latitude +20°, longitude -10° sits above the centre and left of it.
    row = int(round((90 - 20) / 180 * 180))
    col = int(round((-10 + 90) / 180 * 180))
    eye[row - 1:row + 2, col - 1:col + 2] = (10, 180, 30)
    shot = project_rectilinear(eye, 20, 20, 21, 21, look_lat=20, look_lon=-10)
    assert shot[10, 10, 1] > 100
