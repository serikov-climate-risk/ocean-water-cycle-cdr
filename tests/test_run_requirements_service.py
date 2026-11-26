import numpy as np
import pandas as pd

from owcc import requirements, run, service

LIMITS = pd.Series({"goal": 0.1, "breakthrough": 0.2, "threshold": 0.5})


def test_upper_limit_returns_the_best_level_reached():
    assert requirements.rate_upper_limit(0.05, LIMITS) == "goal"
    assert requirements.rate_upper_limit(0.2, LIMITS) == "breakthrough"
    assert requirements.rate_upper_limit(0.9, LIMITS) == "not met"


def test_drift_rating_depends_on_the_whole_interval():
    assert requirements.rate_drift(-0.05, 0.08, LIMITS) == "goal"
    assert requirements.rate_drift(0.05, 0.4, LIMITS) == "threshold"
    assert requirements.rate_drift(-0.1, 0.9, LIMITS) == "inconclusive"
    assert requirements.rate_drift(0.6, 0.9, LIMITS) == "not met"
    assert requirements.rate_drift(-0.9, -0.6, LIMITS) == "not met"


def test_cell_difference_uses_mid_latitudes_only():
    lat = np.array([0.0, 45.0])
    first = np.zeros((10, 2, 3))
    second = np.zeros((10, 2, 3))
    second[:, 0] = 100.0
    second[:, 1] = 2.0
    assert requirements.cell_difference(first, second, lat) == 2.0


def test_ranks_are_formed_within_the_calendar_month():
    time = pd.date_range("2000-01-01", "2002-12-01", freq="MS")
    monthly = pd.DataFrame({"area": np.arange(time.size, dtype=float)}, index=time)
    table = service.indicators(monthly)
    last = table[table.month == time[-1]].iloc[0]
    assert (last.rank_high, last.years) == (1, 3)


def test_stages_come_after_the_stages_they_need():
    seen = set()
    for stage in run.STAGES:
        assert set(stage.after) <= seen
        seen.add(stage.name)
