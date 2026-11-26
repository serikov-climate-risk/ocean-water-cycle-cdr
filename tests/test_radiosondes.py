import numpy as np
import pandas as pd
import pytest

from owcc import radiosondes


def header(year, month, pw):
    line = list(" " * 157)
    line[0] = "#"
    line[1:12] = "XXM00000001"
    line[13:17] = f"{year:4d}"
    line[18:20] = f"{month:02d}"
    line[37:43] = f"{pw:6d}"
    return "".join(line)


def test_header_values_are_read_and_missing_ones_dropped():
    lines = [header(2000, 3, 2534), " 100000 level data", header(2000, 3, -99999),
             header(1970, 3, 1000)]
    table = radiosondes.parse_headers(lines)
    assert table.to_dict("records") == [{"year": 2000, "month": 3, "pw": 25.34}]


def test_a_month_needs_enough_soundings():
    soundings = pd.DataFrame({"year": [2000] * 20, "month": [1] * 16 + [2] * 4,
                              "pw": [10.0] * 20})
    result = radiosondes.monthly_means(soundings)
    assert list(result.index) == [pd.Timestamp("2000-01-01")]


def test_triple_collocation_recovers_known_errors():
    rng = np.random.default_rng(5)
    truth = rng.standard_normal(200000)
    noise = (0.3, 0.5, 0.8)
    a, b, c = (truth + s * rng.standard_normal(truth.size) for s in noise)
    assert radiosondes.triple_collocation(a, b, c) == pytest.approx(noise, abs=0.02)
