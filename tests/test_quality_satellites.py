import numpy as np
import pandas as pd

from owcc import quality, satellites


def test_neighbour_median_finds_a_spike_and_wraps_around():
    field = np.zeros((5, 6))
    field[2, 0] = 9.0
    median = quality.neighbour_median(field)
    assert median[2, 0] == 0.0
    assert field[2, 0] - median[2, 0] == 9.0


def test_inserted_errors_have_the_stated_size_and_stay_non_negative():
    rng = np.random.default_rng(1)
    value = np.full((100, 100), 1.0)
    spread = np.full_like(value, 1.0)
    changed, truth = quality.insert_errors(value, spread, 3.0, rng)
    assert truth.sum() == int(quality.INSERT_SHARE * value.size)
    assert np.allclose(changed[truth], 4.0)
    assert np.allclose(changed[~truth], 1.0)


def test_block_errors_are_contiguous_and_share_a_sign():
    rng = np.random.default_rng(2)
    value = np.full((200, 200), 50.0)
    changed, truth = quality.insert_errors(value, np.ones_like(value), 3.0, rng, block=7)
    assert truth.sum() >= int(quality.INSERT_SHARE * value.size)
    assert set(np.unique(np.abs(changed[truth] - 50.0))) == {3.0}
    assert truth.sum() % 7 == 0


def test_satellite_changes_report_additions_and_removals():
    table = pd.DataFrame({"month": pd.date_range("1991-11-01", periods=3, freq="MS"),
                          "mask": [1 | 2, 1 | 2, 2 | 4]})
    found = satellites.changes(table)
    assert found.to_dict("records") == [
        {"month": pd.Timestamp("1992-01-01"), "added": "F11", "removed": "F08"}]
