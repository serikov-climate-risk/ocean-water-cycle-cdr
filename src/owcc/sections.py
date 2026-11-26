"""Winter water vapour on three latitude sections of the North Atlantic.

Repeats an earlier analysis of the RSS record for 1988-2019 (January and
February means along 55, 60 and 65 north, quadratic fit) and applies the same
steps to HOAPS and ERA5. The longitude limits were read from the map of the
earlier work, so they carry an uncertainty of a few degrees; shifted limits are
tested too.

Usage: python -m owcc.sections  (after owcc.vapour)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from owcc import grid, vapour
from owcc.download import ROOT

OUT = ROOT / "outputs" / "sections"
SECTIONS = {55: (-42, 4), 60: (-40, 6), 65: (-35, 11)}
SHIFTS = (-5, 0, 5)  # degrees added to both longitude limits
SEASONS = {"jan_feb": (1, 2), "jul_aug": (7, 8)}
PERIODS = {"1988-2019": (1988, 2019), "1988-2020": (1988, 2020)}


def section_mean(field: np.ndarray, latitude: int, west: float, east: float) -> np.ndarray:
    """Mean of the valid cells in the two rows around a latitude, month by month."""
    rows = np.abs(grid.LAT - latitude) <= 0.5
    columns = (grid.LON >= west) & (grid.LON <= east)
    part = field[:, rows][:, :, columns].reshape(field.shape[0], -1)
    count = np.isfinite(part).sum(axis=1)
    total = np.where(np.isfinite(part), part, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def season_series(values: np.ndarray, time: pd.DatetimeIndex, months, first: int,
                  last: int) -> pd.Series:
    series = pd.Series(values, index=time)
    series = series[series.index.month.isin(months)
                    & (series.index.year >= first) & (series.index.year <= last)]
    return series.groupby(series.index.year).mean()


def quadratic_fit(series: pd.Series) -> dict:
    """Quadratic fit, its t test against a straight line and the shape of the curve."""
    x = series.index.to_numpy(float)
    y = series.to_numpy()
    centred = x - x.mean()
    design = np.vstack([np.ones_like(x), centred, centred ** 2]).T
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    fitted = design @ beta
    residual = y - fitted
    freedom = x.size - 3
    error = np.sqrt(residual @ residual / freedom * np.linalg.inv(design.T @ design)[2, 2])
    t_value = beta[2] / error
    peak = x.mean() - beta[1] / (2 * beta[2])
    inside = beta[2] < 0 and x[0] < peak < x[-1]
    top = float(np.interp(peak, x, fitted)) if inside else np.nan
    return {
        "mean": float(y.mean()), "quadratic": float(beta[2]),
        "p_quadratic": float(2 * stats.t.sf(abs(t_value), freedom)),
        "r2": float(1 - residual @ residual / np.sum((y - y.mean()) ** 2)),
        "peak_year": float(peak) if inside else np.nan,
        "rise_to_peak": top - float(fitted[0]) if inside else np.nan,
        "fall_after_peak": top - float(fitted[-1]) if inside else np.nan,
    }


def main() -> int:
    cube = vapour.build_cube()
    time = pd.DatetimeIndex(cube["time"].values)
    rows = []
    for record in vapour.RECORDS:
        field = cube[record].values
        for shift in SHIFTS:
            means = {lat: section_mean(field, lat, west + shift, east + shift)
                     for lat, (west, east) in SECTIONS.items()}
            means["all three"] = np.mean(np.vstack(list(means.values())), axis=0)
            for section, values in means.items():
                for season, months in SEASONS.items():
                    for period, (first, last) in PERIODS.items():
                        fit = quadratic_fit(season_series(values, time, months, first, last))
                        rows.append({"record": record, "section": section, "shift": shift,
                                     "season": season, "period": period, **fit})
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "fits.csv", index=False, float_format="%.5g")
    main_case = table[(table["shift"] == 0) & (table["season"] == "jan_feb")]
    print(main_case[["record", "section", "period", "mean", "p_quadratic", "r2", "peak_year",
                     "rise_to_peak", "fall_after_peak"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"))
    summary = table[table["season"] == "jan_feb"].groupby(["record", "period"])[
        "p_quadratic"].agg(["min", "median", "max"])
    print("p value of the curvature over all sections and shifts\n", summary.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
