import numpy as np
import pytest

from owcc import forward


def test_calm_sea_is_more_emissive_in_vertical_polarisation():
    vertical = forward.emissivity(19.35, 290.0, "v")
    horizontal = forward.emissivity(19.35, 290.0, "h")
    assert 0.45 < vertical < 0.70
    assert 0.20 < horizontal < 0.40


def test_polarisations_agree_at_nadir():
    assert forward.emissivity(37.0, 290.0, "v", 0.0) == pytest.approx(
        forward.emissivity(37.0, 290.0, "h", 0.0))


def test_column_water_of_a_uniform_layer():
    z = np.array([0.0, 1.0])  # km
    t = np.array([293.15, 293.15])
    p = np.array([1013.0, 900.0])
    saturation = 6.112 * np.exp(17.62 * 20.0 / (243.12 + 20.0))
    expected = 0.5 * saturation * 100 / (461.5 * 293.15) * 1000
    assert forward.column_water(z, t, p, np.array([0.5, 0.5])) == pytest.approx(expected)
