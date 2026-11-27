import numpy as np
import pandas as pd
import pytest

from owcc import drift, forward, grid, homogeneity, isccp, onedvar, verification


def test_an_isothermal_atmosphere_over_a_black_surface_shows_its_temperature():
    z, p, t, rh = forward.atmosphere("TROPICAL")
    pressure = np.exp(np.interp(onedvar.LEVELS, z, np.log(p)))
    profile = np.stack([pressure, np.full(onedvar.LEVELS.size, 290.0),
                        np.interp(onedvar.LEVELS, z, rh)])
    dark, bright, transmission = onedvar.atmosphere_terms(profile, 0.05, 53.1)
    assert bright == pytest.approx(290.0, abs=0.5)
    # emissivity 0: emission of the air plus the reflected sky (air and cosmic background)
    sky = 290.0 * (1 - transmission) + 2.7 * transmission
    expected = 290.0 * (1 - transmission) + transmission * sky
    assert dark == pytest.approx(expected, abs=1.5)


def test_variational_retrieval_finds_the_state_of_a_linear_model():
    matrix = np.array([[8.0, 3.0, 20.0], [12.0, 6.0, 35.0], [20.0, 9.0, 10.0],
                       [4.0, 1.0, 60.0], [6.0, 2.0, 90.0]])
    slope = np.array([0.5, 1.0, 0.3, 0.6, 1.2])
    truth = np.array([0.2, -0.3, 9.0, 0.1])

    def model(low, high, cloud):
        return 200.0 + matrix @ np.array([low, high, cloud])

    observed = model(truth[0], truth[1], truth[3]) + slope * truth[2]
    result = onedvar.one_dvar(observed, None, np.array([0.0, 0.0, 7.0, 0.05]),
                              np.diag([1.0, 1.0, 25.0, 0.04]), 1e-4 * np.eye(5),
                              np.zeros(5), slope, model)
    assert result["converged"]
    assert result["state"] == pytest.approx(truth, abs=0.05)


def test_steps_are_added_to_the_earlier_months():
    time = pd.date_range("1990-01-01", periods=4, freq="MS")
    result = homogeneity.remove_steps(np.zeros(4), time, [("1990-03", 0.5)])
    assert list(result) == [0.5, 0.5, 0.0, 0.0]


def test_fit_with_a_step_separates_it_from_the_drift():
    months = pd.date_range("1990-01-01", periods=120, freq="MS")
    years = (months.year + (months.month - 0.5) / 12).to_numpy()
    values = pd.Series(0.02 * (years - years[0]) + np.where(np.arange(120) >= 60, 1.0, 0.0),
                       index=months)
    result = drift.with_steps(values, [months[60]], np.random.default_rng(1))
    assert result["drift_with_steps"] == pytest.approx(0.2, abs=1e-6)
    assert result["drift"] > 0.5
    assert result["share_random_as_good"] < 0.05


def test_only_changes_that_can_move_humidity_are_read():
    def line(station, year, month, event):
        text = list(" " * 354)
        text[0:11] = station
        text[84:88] = f"{year:4d}"
        text[89:91] = f"{month:2d}"
        text[100:100 + len(event)] = event
        return "".join(text)

    lines = [line("XXM00000001", 1995, 12, "CHANGE SONDE MODEL"),
             line("XXM00000001", 1996, 99, "CHANGE SONDE MODEL"),
             line("XXM00000001", 1997, 1, "CHANGE WIND EQUIP."),
             line("XXM00000002", 1995, 1, "CHANGE SONDE MODEL")]
    table = drift.parse_history(lines, {"XXM00000001"})
    assert table["month"].tolist() == [pd.Timestamp("1995-12-01")]


def test_cloud_reference_is_moved_to_the_common_longitudes():
    longitude = np.arange(0.5, 360.0)
    field = np.tile(longitude, (180, 1))
    moved = isccp.to_grid(field, grid.LAT, longitude)
    assert moved[0, 0] == pytest.approx(180.5) and moved[0, 180] == pytest.approx(0.5)


def test_interval_of_a_method_difference_and_coverage_of_the_stated_uncertainty():
    truth = np.arange(20.0, 40.0)
    test = pd.DataFrame({"station": np.repeat(list("abcd"), 5), "sonde_vapour": truth,
                         "onedvar_vapour": truth + 1.0, "statistical_vapour": truth + 3.0,
                         "era5_vapour": truth - 1.0, "background_vapour": truth + 5.0,
                         "onedvar_sigma": 0.75, "converged": True, "cost": 1.0})
    found = verification.differences(test, draws=50).set_index("other")
    assert found.loc["statistical", ["rmse_difference", "low", "high"]].tolist() == [-2, -2, -2]
    assert found.loc["era5", "rmse_difference"] == pytest.approx(0.0)
    assert verification.coverage(test)["found"].tolist() == [0.0, 1.0]
