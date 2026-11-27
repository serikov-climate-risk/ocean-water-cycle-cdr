"""The largest monthly precipitation values of HOAPS, looked at one by one.

For each of the largest cell values the module collects what speaks for and
against it: the number of observations, the surrounding cells, the usual value of
the cell in that calendar month, and ERA5 and GPCP at the same place and month.
The labels are screening rules, not proof that a value is right or wrong.

Usage: python -m owcc.extremes  (after owcc.fluxes)
"""

from __future__ import annotations

import warnings

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from owcc import fluxes, quality
from owcc.download import RAW, ROOT

OUT = ROOT / "outputs" / "extremes"
LARGEST = 20
FEW = 0.5  # share of the median number of observations below which support is thin


def label(row: dict) -> str:
    if row["observations"] < FEW * row["median_observations"]:
        return "few observations"
    if row["era5"] >= row["value"] / 3 or row["gpcp"] >= row["value"] / 3:
        return "also high in a reference"
    if row["neighbours"] >= row["value"] / 2:
        return "high in the surroundings only"
    return "isolated, to be flagged"


def largest_cells() -> list[tuple[float, pd.Timestamp, int, int]]:
    found = []
    for month in fluxes.TIME:
        path = fluxes.monthly_file("PRE", month)
        if not path.exists():
            continue
        values, _ = fluxes.read_month("PRE", "rain", month)
        flat = np.where(np.isfinite(values), values, -np.inf).ravel()
        for index in np.argpartition(flat, -LARGEST)[-LARGEST:]:
            if np.isfinite(flat[index]):
                found.append((float(flat[index]), month, *np.unravel_index(index, values.shape)))
    return sorted(found, key=lambda item: -item[0])[:LARGEST]


def main() -> int:
    warnings.filterwarnings("ignore", "All-NaN slice encountered")
    rows = []
    with xr.open_dataset(RAW / "era5_precip_evap_lhf_1988_2020.nc") as era5, \
            xr.open_dataset(RAW / "gpcp_precip_monthly.nc",
                            drop_variables=["time_bnds"]) as gpcp:
        for value, month, row, column in largest_cells():
            with netCDF4.Dataset(fluxes.monthly_file("PRE", month)) as data:
                latitude, longitude = float(data["lat"][row]), float(data["lon"][column])
                field = np.ma.filled(data["rain"][0].astype(np.float32), np.nan)
                count = np.ma.filled(data["numo"][0].astype(np.float32), np.nan)
            same_month = [fluxes.read_month("PRE", "rain", m)[0][row, column]
                          for m in fluxes.TIME[fluxes.TIME.month == month.month]
                          if fluxes.monthly_file("PRE", m).exists()]
            position = int(fluxes.TIME.get_loc(month))
            model = era5["tp"].isel(valid_time=position).sel(
                latitude=latitude, longitude=longitude % 360, method="nearest")
            blend = gpcp["precip"].sel(time=month).sel(lat=latitude, lon=longitude % 360,
                                                       method="nearest")
            item = {"month": month.strftime("%Y-%m"), "lat": latitude, "lon": longitude,
                    "value": value, "observations": float(count[row, column]),
                    "median_observations": float(np.nanmedian(count[np.isfinite(field)])),
                    "neighbours": float(quality.neighbour_median(field)[row, column]),
                    "same_month_median": float(np.nanmedian(same_month)),
                    "era5": float(model) * 1000.0, "gpcp": float(blend.squeeze())}
            item["label"] = label(item)
            rows.append(item)
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "largest_precipitation.csv", index=False, float_format="%.4g")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(table["label"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
