import numpy as np
import pytest

from owcc import diagnostics, release


def test_release_decision_rules():
    ok, warn = release.check("a", "pass", ""), release.check("b", "warning", "")
    assert release.decide([ok]) == "release"
    assert release.decide([ok, warn]) == "release with documented limitations"
    assert release.decide([warn, release.check("c", "not run", "")]) == "hold"
    assert release.decide([release.check("d", "fail", "")]) == "hold"


def test_detrend_removes_a_line_from_every_column():
    time = np.arange(50.0)
    matrix = np.column_stack([2 * time + 1, -time])
    assert np.allclose(diagnostics.detrend(matrix), 0.0)


def test_eof_recovers_an_inserted_pattern():
    rng = np.random.default_rng(0)
    pattern = np.array([1.0, 2.0, -0.5, 0.0])
    signal = rng.standard_normal(500)
    matrix = np.outer(signal, pattern) + 0.01 * rng.standard_normal((500, 4))
    patterns, components, share = diagnostics.eof(matrix - matrix.mean(axis=0), np.ones(4), 1)
    assert share[0] > 0.99
    assert patterns[0] == pytest.approx(pattern * signal.std(), abs=0.05)
    assert abs(np.corrcoef(components[:, 0], signal)[0, 1]) > 0.999


def test_bootstrap_interval_contains_the_true_trend():
    years = np.arange(1990, 2020, 1 / 12)
    values = 0.03 * years + 0.1 * np.random.default_rng(3).standard_normal(years.size)
    low, high = diagnostics.bootstrap_trend(values, years, 12, draws=500)
    assert low < 0.3 < high
