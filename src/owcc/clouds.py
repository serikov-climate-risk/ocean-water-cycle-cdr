"""Cloud fraction over the ocean from CLARA-A3, next to water vapour and precipitation.

CLARA-A3 comes from the AVHRR imagers, so it does not share instruments with the
microwave records. The stage reports trends, steps in the series, the uncertainty
stated by the product, how monthly cloud anomalies move with vapour and rain, and
a comparison with ISCCP H (1988-2016) when it is on disk. ISCCP also uses AVHRR
on the polar orbits, so it is a second record and not an independent truth.

Usage: python -m owcc.clouds  (after owcc.vapour and owcc.fluxes)
"""

from __future__ import annotations

import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from owcc import compare, grid, isccp, series, vapour
from owcc.download import RAW, ROOT, done, load_manifest

OUT = ROOT / "outputs" / "clouds"
CACHE = ROOT / "data" / "processed" / "clara_cloud_fraction_1deg.nc"
FIELDS = {"cloud_fraction": "cfc", "uncertainty": "cfc_unc_mean"}
BASE = (1991, 2020)


def to_one_degree(field: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """A global 0.25 degree field (from 180 west) averaged in blocks of 4 x 4."""
    if latitude[0] > latitude[-1]:
        field = field[::-1]
    blocks = field.reshape(180, 4, 360, 4)
    valid = np.isfinite(blocks)
    count = valid.sum(axis=(1, 3))
    total = np.where(valid, blocks, 0.0).sum(axis=(1, 3))
    return np.where(count >= 8, total / np.maximum(count, 1), np.nan).astype(np.float32)


def read_archive(path) -> dict[pd.Timestamp, dict[str, np.ndarray]]:
    months = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            with netCDF4.Dataset("member", memory=archive.read(name)) as data:
                stamp = netCDF4.num2date(data["time"][0], data["time"].units)
                month = pd.Timestamp(stamp.year, stamp.month, 1)
                latitude = np.asarray(data["lat"][:])
                if not np.isclose(data["lon"][0], -179.875):
                    raise ValueError(f"{name}: unexpected longitudes")
                months[month] = {
                    key: to_one_degree(
                        np.ma.filled(data[variable][0].astype(np.float32), np.nan), latitude)
                    for key, variable in FIELDS.items()}
    return months


def build_cube() -> xr.Dataset:
    manifest = load_manifest()
    names = sorted(n for n in manifest if n.startswith("clara_a3_cloud_fraction"))
    key = ",".join(manifest[n]["sha256"] for n in names)
    if CACHE.exists():
        with xr.open_dataset(CACHE) as cached:
            if cached.attrs.get("input_key") == key:
                return cached.load()
    months: dict = {}
    for name in names:
        months.update(read_archive(RAW / name))
        print(f"read {name}", flush=True)
    time = pd.DatetimeIndex(sorted(months))
    cube = xr.Dataset(
        {field: (("time", "lat", "lon"), np.stack([months[m][field] for m in time]),
                 {"units": "%"}) for field in FIELDS},
        coords={"time": time, "lat": grid.LAT, "lon": grid.LON}, attrs={"input_key": key})
    values = cube["cloud_fraction"].values
    if not (0 <= np.nanmin(values) and np.nanmax(values) <= 100):
        raise ValueError("cloud fraction outside 0 to 100 %")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    cube.to_netcdf(CACHE, encoding={f: {"zlib": True, "complevel": 4} for f in FIELDS})
    return cube


def against_reference(cube: xr.Dataset, reference: xr.DataArray, ocean: np.ndarray):
    """CLARA-A3 and ISCCP on the same cells and months: trends, differences, steps."""
    time = pd.DatetimeIndex(cube["time"].values).intersection(
        pd.DatetimeIndex(reference["time"].values))
    records = {"clara": cube["cloud_fraction"].sel(time=time).values,
               "isccp": reference.sel(time=time).values}
    records = {name: np.where(ocean[None], v, np.nan) for name, v in records.items()}
    departures, levels, _ = compare.regional_series(records, time, grid.LAT, vapour.REGIONS,
                                                    (1991, 2016))
    period = {f"{time[0].year}-{time[-1].year}": (time[0].year, time[-1].year)}
    trends, differences, breaks = compare.tables(
        departures, levels, time, "clara", list(records), list(vapour.REGIONS), period)
    lines = {f"{region}__{name}": v for (region, name), v in departures.items()}
    return trends, differences, breaks, pd.DataFrame(lines, index=time)


def main() -> int:
    cube = build_cube()
    water = vapour.build_cube()
    time = pd.DatetimeIndex(cube["time"].values)
    time = time.intersection(pd.DatetimeIndex(water["time"].values))
    if len(time) < 360:
        raise RuntimeError(f"only {len(time)} common months of cloud data")
    cube, water = cube.sel(time=time), water.sel(time=time)
    years = (time.year + (time.month - 0.5) / 12).to_numpy()
    ocean = np.isfinite(water["hoaps"].values).mean(axis=0) >= 0.95
    cloud = series.anomalies(cube["cloud_fraction"].values, time, BASE)
    moisture = series.anomalies(water["hoaps"].values, time, BASE)
    rain_path = ROOT / "data" / "processed" / "hoaps_precipitation_1deg.nc"
    rain = None
    if rain_path.exists():
        with xr.open_dataset(rain_path) as data:
            rain_time = pd.DatetimeIndex(data["time"].values)
            rain = series.anomalies(data["precipitation"].values, rain_time, (1991, 2014))
    rows, monthly = [], {}
    for region, area in vapour.REGIONS.items():
        mask = ocean & area
        mean = series.area_mean(cloud, grid.LAT, mask)
        monthly[region] = mean
        level = series.area_mean(cube["cloud_fraction"].values, grid.LAT, mask)
        stated = series.area_mean(cube["uncertainty"].values, grid.LAT, mask)
        change = series.trend(mean, years)
        steps = series.break_points(mean - np.polyval(np.polyfit(years, mean, 1), years), time)
        row = {"region": region, "mean_percent": float(np.nanmean(level)),
               "mean_stated_uncertainty": float(np.nanmean(stated)),
               "trend_per_decade": change["per_decade"], "low": change["low"],
               "high": change["high"],
               "steps": "; ".join(f"{s['first_month_after']} {s['step']:+.2f}" for s in steps),
               "correlation_with_water_vapour": float(np.corrcoef(
                   mean, series.area_mean(moisture, grid.LAT, mask))[0, 1])}
        if rain is not None:
            shared = time.intersection(rain_time)
            wet = series.area_mean(rain[rain_time.get_indexer(shared)], grid.LAT, mask)
            row["correlation_with_precipitation"] = float(np.corrcoef(
                mean[time.get_indexer(shared)], wet)[0, 1])
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary.csv", index=False, float_format="%.5g")
    pd.DataFrame(monthly, index=time).to_csv(OUT / "monthly_anomalies.csv",
                                             index_label="month", float_format="%.5g")
    second = None
    if done(isccp.COMBINED):
        with xr.open_dataset(RAW / isccp.COMBINED) as data:
            found = against_reference(cube, data["cloud_fraction"].load(), ocean)
        for name, rows_ in zip(("trends", "differences", "breaks"), found):
            pd.DataFrame(rows_).to_csv(OUT / f"reference_{name}.csv", index=False,
                                       float_format="%.5g")
        second = found[3]
        print(pd.DataFrame(found[1]).to_string(index=False,
                                               float_format=lambda v: f"{v:.3f}"))
        print(pd.DataFrame(found[0])[["region", "record", "per_decade", "low", "high"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"))
    figure, axes = plt.subplots(len(monthly), 1, figsize=(9, 9), sharex=True)
    for axis, (region, values) in zip(axes, monthly.items()):
        if second is None:
            line = pd.Series(values, index=time)
            axis.plot(line.index, line.values, linewidth=0.6)
            axis.plot(line.index, line.rolling(12, center=True).mean(), linewidth=1.5)
        else:  # both records on the same cells, months and base period
            for record, label in (("clara", "CLARA-A3"), ("isccp", "ISCCP H")):
                line = second[f"{region}__{record}"].rolling(12, center=True).mean()
                axis.plot(line.index, line.values, linewidth=1.5, label=label)
            axis.legend(fontsize=7)
        axis.set_title(region.replace("_", " "), fontsize=9)
        axis.axhline(0, color="black", linewidth=0.5)
    figure.suptitle("Cloud fraction anomaly over the ocean (%)"
                    + (", 12-month means, same cells, 1988-2016" if second is not None
                       else ", CLARA-A3"), fontsize=10)
    figure.tight_layout()
    figure.savefig(OUT / "cloud_fraction.png", dpi=130)
    plt.close(figure)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
