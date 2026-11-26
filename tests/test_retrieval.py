import numpy as np
import xarray as xr

from owcc import grid, retrieval


def test_cells_keep_position_after_the_longitude_shift():
    lon = np.arange(0.125, 360.0, 0.25)
    signed = (lon + 180) % 360 - 180
    field = np.broadcast_to(signed, (720, 1440))
    mean = retrieval.cell_mean(retrieval.to_cells(field), np.ones((180, 360, 16), bool))
    np.testing.assert_allclose(mean[0], grid.LON)


def test_cells_with_few_pixels_are_dropped():
    blocks = np.ones((1, 2, 16))
    inside = np.zeros_like(blocks, dtype=bool)
    inside[0, 0, :retrieval.MIN_PIXELS] = True
    inside[0, 1, :retrieval.MIN_PIXELS - 1] = True
    mean = retrieval.cell_mean(blocks, inside)
    assert mean[0, 0] == 1.0 and np.isnan(mean[0, 1])


def test_pairs_respect_the_time_windows():
    shape = (720, 1440)
    data = {}
    for direction in ("asc", "dsc"):
        offset = np.full(shape, 5.8 if direction == "asc" else 20.0)
        data[f"time_offset_{direction}"] = (("lat", "lon"), offset)
        for channel in retrieval.CHANNELS:
            data[f"fcdr_tb{channel}_{direction}"] = (("lat", "lon"), np.full(shape, 200.0))
        data[f"eia_19v_{direction}"] = (("lat", "lon"), np.full(shape, 54.0))
    zero = np.zeros((1, 180, 360))
    reference = xr.Dataset(
        {name: (("hour", "lat", "lon"), zero + value) for name, value in
         (("tcwv", 30.0), ("tclw", 0.1), ("u10", 3.0), ("v10", 4.0), ("tp", 0.0005))},
        coords={"hour": [6]})
    ocean = np.zeros((180, 360), bool)
    ocean[90, :10] = True
    tables = retrieval.match_day(xr.Dataset(data), reference, ocean)
    # 5.8 h is within half an hour of 6 h and inside the rain hour that ends at 6 h
    assert len(tables["state"]) == 10 and len(tables["rain"]) == 10
    assert np.allclose(tables["state"]["wind_speed"], 5.0)
    assert np.allclose(tables["rain"]["rain"], 0.5)


def test_rain_scores():
    truth = np.array([True, True, False, False])
    flagged = np.array([True, False, True, False])
    result = retrieval.rain_scores(truth, flagged)
    assert result["probability_of_detection"] == 0.5
    assert result["false_alarm_ratio"] == 0.5
    assert abs(result["critical_success_index"] - 1 / 3) < 1e-12
