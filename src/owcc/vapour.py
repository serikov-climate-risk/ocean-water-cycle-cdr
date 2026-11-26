"""Water vapour over the ocean: HOAPS against ERA5 and the RSS merged record.

Builds the common monthly 1 degree data set (only when an input has changed),
then writes trends, differences, stability, break points and figures to
outputs/vapour.

Usage: python -m owcc.vapour
"""

from __future__ import annotations

import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from owcc import compare, grid, series
from owcc.download import RAW, ROOT, load_manifest

INPUTS = ("hoaps_tcwv_tcdr_1988_2014.zip", "hoaps_tcwv_icdr_2015_2020.zip",
          "era5_tcwv_wind_sst_1988_2020.nc", "remss_merged_vapour_1988_2025.nc")
CUBE = ROOT / "data" / "processed" / "vapour_1deg.nc"
OUT = ROOT / "outputs" / "vapour"
TIME = pd.date_range("1988-01-01", "2020-12-01", freq="MS")
RECORDS = ("hoaps", "era5", "remss")
LABELS = {"hoaps": "HOAPS 4.0", "era5": "ERA5", "remss": "RSS merged"}

# The longitude limits of the two ocean sectors are choices of this study.
REGIONS = {
    "global_70": grid.box((-70, 70)),
    "tropics_20": grid.box((-20, 20)),
    "north_atlantic": grid.box((40, 70), (-70, 0)),
    "north_pacific": grid.box((40, 70), (140, -120)),
}
PERIODS = {"1988-2020": (1988, 2020), "1988-2019": (1988, 2019), "1988-2014": (1988, 2014)}


def input_key() -> str:
    manifest = load_manifest()
    joined = "".join(manifest[name]["sha256"] for name in INPUTS)
    code = (ROOT / "src" / "owcc" / "grid.py").read_bytes()
    return hashlib.sha256(joined.encode() + code).hexdigest()


def read_hoaps() -> np.ndarray:
    parts = []
    for year in range(1988, 2021):
        path = ROOT / "data" / "interim" / "hoaps" / f"hoaps-g.r30.m01.wvpa.{year}.nc"
        with xr.open_dataset(path) as data:
            months = pd.DatetimeIndex(data["time"].values)
            if not months.equals(TIME[TIME.year == year]):
                raise ValueError(f"{path.name}: unexpected months")
            parts.append(grid.hoaps_to_grid(data["wvpa"].values, data["lat"].values))
    return np.concatenate(parts)


def read_era5(block: int = 60) -> np.ndarray:
    with xr.open_dataset(RAW / "era5_tcwv_wind_sst_1988_2020.nc") as data:
        if data.sizes["valid_time"] != TIME.size:
            raise ValueError("ERA5: unexpected number of months")
        return np.concatenate([
            grid.points_to_grid(data["tcwv"].isel(valid_time=slice(i, i + block)).values)
            for i in range(0, TIME.size, block)])


def read_remss() -> np.ndarray:
    with xr.open_dataset(RAW / "remss_merged_vapour_1988_2025.nc", decode_times=False) as data:
        first = float(data["time"][0])
        if not 1988.0 <= first < 1988.1:
            raise ValueError(f"RSS: record starts at {first}")
        if not (np.allclose(data["latitude"], grid.LAT) and np.allclose(data["longitude"], grid.LON)):
            raise ValueError("RSS: unexpected grid")
        values = data["merged_vapor"].isel(time=slice(0, TIME.size))
        return values.transpose("time", "latitude", "longitude").values.astype(np.float32)


def build_cube() -> xr.Dataset:
    key = input_key()
    if CUBE.exists():
        with xr.open_dataset(CUBE) as cached:
            if cached.attrs.get("input_key") == key:
                return cached.load()
    readers = {"hoaps": read_hoaps, "era5": read_era5, "remss": read_remss}
    cube = xr.Dataset(
        {name: (("time", "lat", "lon"), readers[name](), {"units": "kg m-2"})
         for name in RECORDS},
        coords={"time": TIME, "lat": grid.LAT, "lon": grid.LON},
        attrs={"title": "Monthly total column water vapour on a common 1 degree grid",
               "input_key": key, "inputs": ", ".join(INPUTS)},
    )
    CUBE.parent.mkdir(parents=True, exist_ok=True)
    cube.to_netcdf(CUBE, encoding={n: {"zlib": True, "complevel": 4} for n in RECORDS})
    return cube


def analyse(cube: xr.Dataset) -> dict:
    time = pd.DatetimeIndex(cube["time"].values)
    records = {name: cube[name].values for name in RECORDS}
    monthly, levels, mask = compare.regional_series(records, time, grid.LAT, REGIONS,
                                                    (1991, 2020))
    trends, differences, breaks = compare.tables(
        monthly, levels, time, "hoaps", list(RECORDS), list(REGIONS), PERIODS)
    winters = []
    for region in REGIONS:
        for period, (first, last) in PERIODS.items():
            for name in RECORDS:
                winters.append({"region": region, "period": period, "record": name,
                                **winter_trend(monthly[(region, name)], time, first, last)})
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {"trends": trends, "differences": differences, "breaks": breaks, "winter": winters}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.5g")
    pd.DataFrame({f"{r}__{n}": v for (r, n), v in monthly.items()}, index=time).to_csv(
        OUT / "monthly_anomalies.csv", index_label="month", float_format="%.5g")
    summary = {"input_key": cube.attrs["input_key"], "common_cells": int(mask.sum())}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    figures(monthly, time)
    return {**summary, **tables}


def winter_trend(values: np.ndarray, time: pd.DatetimeIndex, first: int, last: int) -> dict:
    """Linear and quadratic fit of December to February means, labelled by January."""
    season = pd.Series(values, index=time)
    season = season[season.index.month.isin([12, 1, 2])]
    label = season.index.year + (season.index.month == 12)
    grouped = season.groupby(label)
    winter = grouped.mean()[grouped.count() == 3]
    winter = winter[(winter.index >= first) & (winter.index <= last)]
    x = winter.index.to_numpy(float)
    centred = x - x.mean()
    design = np.vstack([np.ones_like(x), centred, centred ** 2]).T
    beta = np.linalg.lstsq(design, winter.to_numpy(), rcond=None)[0]
    residual = winter.to_numpy() - design @ beta
    variance = residual @ residual / (x.size - 3)
    error = np.sqrt(variance * np.linalg.inv(design.T @ design)[2, 2])
    linear = series.trend(winter.to_numpy(), x)
    return {"per_decade": linear["per_decade"], "low": linear["low"], "high": linear["high"],
            "quadratic": float(beta[2]), "quadratic_t": float(beta[2] / error),
            "turning_year": float(x.mean() - beta[1] / (2 * beta[2]))}


def figures(monthly: dict, time: pd.DatetimeIndex) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, title, names, value in (
        ("anomalies", "Water vapour anomaly (kg m$^{-2}$), 12-month mean", RECORDS,
         lambda r, n: monthly[(r, n)]),
        ("differences", "HOAPS minus reference, anomalies (kg m$^{-2}$)", ("era5", "remss"),
         lambda r, n: monthly[(r, "hoaps")] - monthly[(r, n)]),
    ):
        figure, axes = plt.subplots(len(REGIONS), 1, figsize=(9, 10), sharex=True)
        for axis, region in zip(axes, REGIONS):
            for name in names:
                line = pd.Series(value(region, name), index=time)
                if filename == "anomalies":
                    line = line.rolling(12, center=True).mean()
                axis.plot(line.index, line.values, label=LABELS[name], linewidth=1)
            axis.axvline(pd.Timestamp("2015-01-01"), color="grey", linestyle=":", linewidth=1)
            axis.axhline(0, color="black", linewidth=0.5)
            axis.set_title(region.replace("_", " "), fontsize=9)
        axes[0].legend(fontsize=8, ncol=3)
        figure.suptitle(title + "  (dotted: start of the HOAPS interim record)", fontsize=10)
        figure.tight_layout()
        figure.savefig(OUT / f"{filename}.png", dpi=130)
        plt.close(figure)


def main() -> int:
    result = analyse(build_cube())
    print(f"common ocean cells: {result['common_cells']}")
    for name in ("trends", "differences", "breaks", "winter"):
        table = pd.DataFrame(result[name])
        if name == "trends":
            table = table[["region", "period", "record", "per_decade", "low", "high",
                           "percent_per_decade", "r2", "r2_annual"]]
        if name == "winter":
            table = table[table.region == "north_atlantic"]
        print(f"\n== {name}\n{table.to_string(index=False, float_format=lambda v: f'{v:.3f}')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
