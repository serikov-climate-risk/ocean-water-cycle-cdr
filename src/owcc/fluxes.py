"""Precipitation, evaporation, latent heat flux and wind over the ocean, 1988-2014.

HOAPS 4.0 is compared with ERA5 on the 1 degree grid and, for precipitation,
with GPCP on its own 2.5 degree grid. A reference whose file is not on disk yet
is left out and joins at the next run.

Usage: python -m owcc.fluxes
"""

from __future__ import annotations

import json

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from owcc import compare, grid
from owcc.download import RAW, ROOT, done
from owcc.ingest import INTERIM

TIME = pd.date_range("1988-01-01", "2014-12-01", freq="MS")
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "fluxes"
BASE = (1991, 2014)
PERIODS = {"1988-2014": (1988, 2014)}

# quantity: HOAPS code, HOAPS variable, unit
QUANTITIES = {
    "precipitation": ("PRE", "rain", "mm d-1"),
    "evaporation": ("EVA", "evap", "mm d-1"),
    "latent_heat": ("LHF", "late", "W m-2"),
    "wind": ("SWS", "wind", "m s-1"),
}
# quantity: file, variable, factor to the HOAPS unit and sign convention
ERA5_SOURCES = {
    "precipitation": ("era5_precip_evap_lhf_1988_2020.nc", "tp", 1000.0, "m"),
    "evaporation": ("era5_precip_evap_lhf_1988_2020.nc", "e", -1000.0, "m"),
    "latent_heat": ("era5_precip_evap_lhf_1988_2020.nc", "slhf", -1.0 / 86400.0, "J"),
    "wind": ("era5_tcwv_wind_sst_1988_2020.nc", "si10", 1.0, "m s"),
}
REGIONS = {"global_70": grid.box((-70, 70)), "tropics_20": grid.box((-20, 20)),
           "north_atlantic": grid.box((40, 70), (-70, 0)),
           "north_pacific": grid.box((40, 70), (140, -120))}


def monthly_file(code: str, month: pd.Timestamp):
    return INTERIM / code / f"{code}mm{month:%Y%m%d}000000213SCPOS01GL.nc"


def read_month(code: str, variable: str, month: pd.Timestamp):
    """One monthly field with missing values as NaN, and its latitudes."""
    with netCDF4.Dataset(monthly_file(code, month)) as data:
        values = np.ma.filled(data[variable][0].astype(np.float32), np.nan)
        return values, np.asarray(data["lat"][:])


def save(path, name: str, values: np.ndarray, lat: np.ndarray, lon: np.ndarray, unit: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    xr.Dataset({name: (("time", "lat", "lon"), values, {"units": unit})},
               coords={"time": TIME, "lat": lat, "lon": lon}
               ).to_netcdf(temporary, encoding={name: {"zlib": True, "complevel": 4}})
    temporary.replace(path)


def hoaps_cube(quantity: str) -> np.ndarray:
    """HOAPS on the 1 degree grid; cached, so an interrupted run loses one quantity at most."""
    code, variable, unit = QUANTITIES[quantity]
    path = PROCESSED / f"hoaps_{quantity}_1deg.nc"
    if path.exists():
        with xr.open_dataset(path) as cached:
            return cached[quantity].values
    parts = []
    for year in range(1988, 2015):
        months = [read_month(code, variable, m) for m in TIME[TIME.year == year]]
        parts.append(grid.hoaps_to_grid(np.stack([v for v, _ in months]), months[0][1]))
        print(f"  {quantity} {year}", flush=True)
    cube = np.concatenate(parts)
    save(path, quantity, cube, grid.LAT, grid.LON, unit)
    return cube


def era5_cube(quantity: str, block: int = 60) -> np.ndarray | None:
    name, variable, factor, unit_start = ERA5_SOURCES[quantity]
    if not done(name):
        return None
    with xr.open_dataset(RAW / name) as data:
        field = data[variable].isel(valid_time=slice(0, TIME.size))
        if not str(field.attrs.get("units", "")).startswith(unit_start):
            raise ValueError(f"{name} {variable}: unexpected unit {field.attrs.get('units')}")
        if not pd.DatetimeIndex(field["valid_time"].values).normalize().equals(TIME):
            raise ValueError(f"{name}: unexpected months")
        return factor * np.concatenate([
            grid.points_to_grid(field.isel(valid_time=slice(i, i + block)).values)
            for i in range(0, TIME.size, block)])


def coarsen_to_2p5(values: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """One 0.5 degree HOAPS field on the global 2.5 degree grid (half the cells needed)."""
    if latitude[0] > latitude[-1]:
        values = values[::-1]
    blocks = values.reshape(64, 5, 144, 5)
    valid = np.isfinite(blocks)
    count = valid.sum(axis=(1, 3))
    total = np.where(valid, blocks, 0.0).sum(axis=(1, 3))
    result = np.full((72, 144), np.nan, dtype=np.float32)
    result[4:68] = np.where(count >= 13, total / np.maximum(count, 1), np.nan)
    return result


def gpcp_pair() -> tuple[dict, np.ndarray, dict]:
    """HOAPS precipitation and GPCP on the 2.5 degree grid of GPCP."""
    path = PROCESSED / "hoaps_precipitation_2p5deg.nc"
    lat = np.arange(-88.75, 90.0, 2.5)
    lon = np.arange(-178.75, 180.0, 2.5)
    if path.exists():
        with xr.open_dataset(path) as cached:
            hoaps = cached["precipitation"].values
    else:
        hoaps = np.stack([coarsen_to_2p5(*read_month("PRE", "rain", m)) for m in TIME])
        save(path, "precipitation", hoaps, lat, lon, "mm d-1")
    with xr.open_dataset(RAW / "gpcp_precip_monthly.nc", drop_variables=["time_bnds"]) as data:
        field = data["precip"].sel(time=slice("1988-01-01", "2014-12-31"))
        if not np.allclose(field["lat"], lat) or field.sizes["time"] != TIME.size:
            raise ValueError("GPCP: unexpected grid or months")
        gpcp = np.roll(field.values, 72, axis=2)  # 0..360 east to -180..180
    regions = {
        name: np.broadcast_to(((lat >= south) & (lat <= north))[:, None], (lat.size, lon.size))
        for name, (south, north) in {"global_70": (-70, 70), "tropics_20": (-20, 20)}.items()
    }
    return {"hoaps": hoaps, "gpcp": gpcp}, lat, regions


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    trends, differences, breaks, monthly, used = [], [], [], {}, {}

    def add(quantity, records, lat, regions, label):
        departures, levels, mask = compare.regional_series(records, TIME, lat, regions, BASE)
        found = compare.tables(departures, levels, TIME, "hoaps", list(records),
                               list(regions), PERIODS)
        for target, rows in zip((trends, differences, breaks), found):
            target.extend({"quantity": quantity, "comparison": label, **row} for row in rows)
        for (region, name), values in departures.items():
            monthly[f"{quantity}__{label}__{region}__{name}"] = values
        used[f"{quantity}__{label}"] = {"records": list(records), "common_cells": int(mask.sum())}

    for quantity in QUANTITIES:
        records = {"hoaps": hoaps_cube(quantity)}
        reference = era5_cube(quantity)
        if reference is not None:
            records["era5"] = reference
        add(quantity, records, grid.LAT, REGIONS, "1deg")
        print(f"{quantity}: {', '.join(records)}", flush=True)
    records, lat, regions = gpcp_pair()
    add("precipitation", records, lat, regions, "gpcp")

    for name, rows in (("trends", trends), ("differences", differences), ("breaks", breaks)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.5g")
    pd.DataFrame(monthly, index=TIME).to_csv(OUT / "monthly_anomalies.csv",
                                             index_label="month", float_format="%.5g")
    (OUT / "summary.json").write_text(json.dumps(used, indent=2), encoding="utf-8")
    return {"trends": trends, "differences": differences, "breaks": breaks}


def main() -> int:
    for name, rows in run().items():
        print(f"\n== {name}")
        table = pd.DataFrame(rows)
        if table.empty:
            continue
        if name == "trends":
            table = table[["quantity", "comparison", "region", "record", "mean",
                           "per_decade", "low", "high"]]
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
