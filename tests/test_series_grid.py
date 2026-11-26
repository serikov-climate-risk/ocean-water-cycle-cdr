import numpy as np
import pandas as pd
import pytest

from owcc import grid, series

TIME = pd.date_range("1991-01-01", "2020-12-01", freq="MS")
YEARS = (TIME.year + (TIME.month - 0.5) / 12).to_numpy()


def red_noise(r: float, size: int, seed: int = 0) -> np.ndarray:
    values = np.random.default_rng(seed).standard_normal(size)
    for i in range(1, size):
        values[i] += r * values[i - 1]
    return values


def test_trend_recovers_a_known_slope():
    result = series.trend(0.04 * YEARS + 0.01 * red_noise(0.0, YEARS.size), YEARS)
    assert result["per_decade"] == pytest.approx(0.4, abs=0.01)
    assert result["low"] < 0.4 < result["high"]


def test_autocorrelation_widens_the_interval():
    noisy = red_noise(0.8, YEARS.size)
    shuffled = np.random.default_rng(2).permutation(noisy)
    wide = series.trend(noisy, YEARS)
    narrow = series.trend(shuffled, YEARS)
    assert wide["high"] - wide["low"] > 1.5 * (narrow["high"] - narrow["low"])


def test_anomalies_remove_the_seasonal_cycle():
    cycle = 10 + 3 * np.sin(2 * np.pi * TIME.month.to_numpy() / 12)
    field = np.repeat(cycle[:, None], 2, axis=1)
    assert np.allclose(series.anomalies(field, TIME), 0.0, atol=1e-5)


def test_break_point_finds_an_inserted_step():
    values = 0.2 * red_noise(0.3, TIME.size)
    values[TIME >= "2006-04-01"] += 0.5
    found = series.break_point(values, TIME, draws=500)
    assert found["first_month_after"] == "2006-04"
    assert found["step"] == pytest.approx(0.5, abs=0.1)
    assert found["p"] < 0.01


def test_break_point_stays_quiet_without_a_step():
    assert series.break_point(red_noise(0.5, TIME.size, seed=4), TIME, draws=500)["p"] > 0.05


def test_two_steps_are_both_found():
    values = 0.1 * red_noise(0.2, TIME.size, seed=7)
    values[TIME >= "1999-01-01"] += 0.6
    values[TIME >= "2010-01-01"] -= 0.9
    months = [b["first_month_after"] for b in series.break_points(values, TIME, draws=500)]
    assert months == ["1999-01", "2010-01"]


def test_area_mean_weights_by_latitude_and_ignores_gaps():
    lat = np.array([0.0, 60.0])
    field = np.array([[[1.0, np.nan], [4.0, 4.0]]])
    result = series.area_mean(field, lat, np.ones((2, 2), dtype=bool))
    assert result[0] == pytest.approx((1.0 + 0.5 * 4 + 0.5 * 4) / 2.0)


def test_half_degree_cells_are_placed_on_the_one_degree_grid():
    lat = np.arange(79.75, -80.0, -0.5)
    field = np.broadcast_to(lat[None, :, None], (1, lat.size, 720)).astype(np.float32)
    result = grid.hoaps_to_grid(field, lat)
    row = int(np.where(grid.LAT == 40.5)[0][0])
    assert result[0, row, 0] == pytest.approx(40.5)
    assert np.isnan(result[0, 0, 0]) and np.isnan(result[0, -1, 0])


def test_point_grid_keeps_position_in_both_directions():
    lat = np.arange(90.0, -90.01, -0.5)
    lon = np.arange(0.0, 360.0, 0.5)
    by_lat = grid.points_to_grid(np.broadcast_to(lat[None, :, None], (1, lat.size, lon.size)))
    assert np.allclose(by_lat[0, :, 0], grid.LAT)
    signed = (lon + 180) % 360 - 180
    by_lon = grid.points_to_grid(np.broadcast_to(signed[None, None, :], (1, lat.size, lon.size)))
    assert np.allclose(by_lon[0, 0, :-1], grid.LON[:-1])


def test_box_may_cross_the_date_line():
    area = grid.box((40, 70), (140, -120))
    row = int(np.where(grid.LAT == 50.5)[0][0])
    assert area[row, 0] and area[row, -1]
    assert not area[row, 180]
