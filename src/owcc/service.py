"""Climate service layer on the water vapour record: normals, indicators, bulletin.

Normals are 1991-2020 means per calendar month and cell. The bulletin describes
the last month of the record and ranks it against the same calendar month of all
years.

Usage: python -m owcc.service [YYYY-MM]
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from owcc import grid, series, vapour
from owcc.download import RAW, ROOT, done

OUT = ROOT / "outputs" / "service"
NORMAL = (1991, 2020)


def normals(field: np.ndarray, time: pd.DatetimeIndex) -> np.ndarray:
    """Mean per calendar month (12, lat, lon) over the normal period."""
    result = []
    for month in range(1, 13):
        select = (time.month == month) & (time.year >= NORMAL[0]) & (time.year <= NORMAL[1])
        values = field[select]
        count = np.isfinite(values).sum(axis=0)
        total = np.where(np.isfinite(values), values, 0.0).sum(axis=0)
        result.append(np.where(count >= 20, total / np.maximum(count, 1), np.nan))
    return np.stack(result).astype(np.float32)


def indicators(monthly: pd.DataFrame) -> pd.DataFrame:
    """For every region and month: anomaly, rank among the same calendar month, percentile."""
    rows = []
    for region in monthly.columns:
        values = monthly[region]
        grouped = values.groupby(values.index.month)
        rank = grouped.rank(ascending=False, method="min")
        percentile = grouped.rank(pct=True) * 100
        rows.append(pd.DataFrame({
            "month": values.index, "region": region, "anomaly": values.to_numpy(),
            "rank_high": rank.to_numpy(), "years": grouped.transform("count").to_numpy(),
            "percentile": percentile.to_numpy(),
            "running_12_months": values.rolling(12).mean().to_numpy(),
        }))
    return pd.concat(rows, ignore_index=True)


def nao_index() -> pd.Series | None:
    if not done("nao_monthly.txt"):
        return None
    table = pd.read_csv(RAW / "nao_monthly.txt", sep=r"\s+", header=None,
                        names=["year", "month", "nao"])
    dates = pd.to_datetime(dict(year=table.year, month=table.month, day=1))
    return pd.Series(table.nao.to_numpy(), index=dates)


def nao_link(monthly: pd.DataFrame) -> list[dict]:
    """Correlation of winter (December to February) anomalies with the winter NAO index."""
    index = nao_index()
    if index is None:
        return []

    def winters(values: pd.Series) -> pd.Series:
        season = values[values.index.month.isin([12, 1, 2])]
        label = season.index.year + (season.index.month == 12)
        grouped = season.groupby(label)
        return grouped.mean()[grouped.count() == 3]

    nao = winters(index)
    rows = []
    for region in monthly.columns:
        values = winters(monthly[region])
        both = values.index.intersection(nao.index)
        detrended = [v[both].to_numpy() - np.polyval(np.polyfit(both, v[both], 1), both)
                     for v in (values, nao)]
        rows.append({"region": region, "winters": int(both.size),
                     "correlation_detrended": float(np.corrcoef(*detrended)[0, 1])})
    return rows


def bulletin_text(table: pd.DataFrame, month: pd.Timestamp) -> str:
    now = table[table.month == month]
    lines = [f"# Water vapour over the ocean, {month:%B %Y}", "",
             f"HOAPS 4.0 monthly means, anomalies against {NORMAL[0]}-{NORMAL[1]}. "
             "Research study on open data, not a CM SAF or DWD product.", "",
             "| Region | Anomaly (kg m-2) | Rank for this calendar month | "
             "Last 12 months (kg m-2) |", "|---|---|---|---|"]
    for row in now.itertuples():
        lines.append(f"| {row.region.replace('_', ' ')} | {row.anomaly:+.2f} | "
                     f"{int(row.rank_high)} of {int(row.years)} | "
                     f"{row.running_12_months:+.2f} |")
    lines += ["", "Rank 1 is the highest value for this calendar month in the record.",
              "Differences from other data sets and known steps in the record are listed "
              "in the validation report; trends should be read together with them.",
              "", "![anomaly map](anomaly_map.png)", ""]
    return "\n".join(lines)


def anomaly_map(field: np.ndarray, month: pd.Timestamp, path) -> None:
    figure, axis = plt.subplots(figsize=(9, 4.2))
    limit = float(np.nanpercentile(np.abs(field), 98))
    image = axis.imshow(field, origin="lower", extent=(-180, 180, -90, 90),
                        cmap="BrBG", vmin=-limit, vmax=limit)
    axis.set_title(f"Water vapour anomaly {month:%B %Y} against 1991-2020 (kg m$^{{-2}}$)",
                   fontsize=10)
    axis.set_xlabel("longitude")
    axis.set_ylabel("latitude")
    figure.colorbar(image, ax=axis, shrink=0.85)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cube = vapour.build_cube()
    time = pd.DatetimeIndex(cube["time"].values)
    field = cube["hoaps"].values
    normal = normals(field, time)
    xr.Dataset(
        {"water_vapour_normal": (("month", "lat", "lon"), normal, {
            "units": "kg m-2", "standard_name": "atmosphere_mass_content_of_water_vapor",
            "long_name": "mean total column water vapour of the calendar month, 1991-2020",
            "cell_methods": "time: mean within months time: mean over years"})},
        coords={
            "month": ("month", np.arange(1, 13), {"long_name": "calendar month", "units": "1"}),
            "lat": ("lat", grid.LAT, {"units": "degrees_north", "standard_name": "latitude"}),
            "lon": ("lon", grid.LON, {"units": "degrees_east", "standard_name": "longitude"}),
        },
        attrs={"title": "HOAPS 4.0 water vapour normals 1991-2020 on a 1 degree grid",
               "Conventions": "CF-1.8",
               "source": "derived from HOAPS 4.0 (CM SAF); research study"},
    ).to_netcdf(OUT / "normals_1991_2020.nc")
    departure = series.anomalies(field, time, NORMAL)
    mask = np.isfinite(field).mean(axis=0) >= 0.95
    monthly = pd.DataFrame(
        {name: series.area_mean(departure, grid.LAT, mask & area)
         for name, area in vapour.REGIONS.items()}, index=time)
    table = indicators(monthly)
    table.to_csv(OUT / "indicators.csv", index=False, float_format="%.5g")
    month = pd.Timestamp(argv[0] + "-01") if argv else time[-1]
    anomaly_map(departure[time.get_loc(month)], month, OUT / "anomaly_map.png")
    (OUT / "bulletin.md").write_text(bulletin_text(table, month), encoding="utf-8")
    (OUT / "nao_link.json").write_text(json.dumps(nao_link(monthly), indent=2), encoding="utf-8")
    print((OUT / "bulletin.md").read_text(encoding="utf-8"))
    print(json.dumps(nao_link(monthly)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
