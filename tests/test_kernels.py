import numpy as np
import pytest

from owcc import kernels, series


@pytest.mark.parametrize("name", ["dask"] + kernels.available())
def test_every_version_agrees_with_numpy(name):
    field, weight = kernels.sample(steps=100, cells=500)
    field[3] = np.nan  # a month without data
    function = (kernels.area_mean_dask if name == "dask"
                else kernels.area_mean_compiled(name))
    expected = kernels.area_mean_numpy(field, weight)
    assert np.isnan(expected[3])
    np.testing.assert_allclose(function(field, weight), expected, rtol=1e-6)


def test_numpy_kernel_matches_the_series_function():
    lat = np.array([0.0, 60.0])
    field = np.random.default_rng(0).random((5, 2, 3)).astype(np.float32)
    weight = np.repeat(np.cos(np.deg2rad(lat)), 3)
    expected = series.area_mean(field, lat, np.ones((2, 3), dtype=bool))
    np.testing.assert_allclose(
        kernels.area_mean_numpy(field.reshape(5, -1), weight), expected, rtol=1e-6)
