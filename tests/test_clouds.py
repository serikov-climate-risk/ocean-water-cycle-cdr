import numpy as np

from owcc import clouds, grid


def test_blocks_keep_position_and_need_half_of_the_pixels():
    latitude = np.arange(-89.875, 90.0, 0.25)
    field = np.broadcast_to(latitude[:, None], (720, 1440)).copy()
    field[:4, :3] = np.nan  # 12 of 16 pixels missing in the first cell
    result = clouds.to_one_degree(field, latitude)
    assert np.isnan(result[0, 0])
    np.testing.assert_allclose(result[:, 5], grid.LAT)


def test_north_to_south_files_are_turned():
    latitude = np.arange(89.875, -90.0, -0.25)
    field = np.broadcast_to(latitude[:, None], (720, 1440))
    np.testing.assert_allclose(clouds.to_one_degree(field, latitude)[:, 0], grid.LAT)
