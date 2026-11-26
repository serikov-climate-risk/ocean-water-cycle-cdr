import datetime as dt

import numpy as np

from owcc import arco, grid
from owcc.fetch import SAMPLE_DAYS, TB_YEARS, arco_items

LAT = np.arange(90.0, -90.01, -0.25)
LON = np.arange(0.0, 360.0, 0.25)


def test_averaging_keeps_position():
    north = arco.quarter_to_one_degree(np.broadcast_to(LAT[:, None], arco.SHAPE))
    assert north.shape == (180, 360)
    assert np.allclose(north[:, 5], grid.LAT)
    signed = (LON + 180) % 360 - 180
    east = arco.quarter_to_one_degree(np.broadcast_to(signed[None, :], arco.SHAPE))
    assert np.allclose(east[0, :-1], grid.LON[:-1])


def test_every_hour_of_the_day_occurs_in_the_sample():
    hours = set()
    for item in arco_items(SAMPLE_DAYS[0]):
        hours.update(arco.hours_for(item.day, TB_YEARS, SAMPLE_DAYS))
    assert hours == set(range(24))


def test_chunk_index_counts_hours_from_1900():
    url = arco.chunk_url("tcwv", dt.date(1900, 1, 2), 3)
    assert url.endswith("total_column_water_vapour/27.0.0")
