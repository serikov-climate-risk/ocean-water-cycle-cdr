"""Check the satellite and reanalysis water vapour against island radiosondes.

IGRA derived files give the precipitable water from the surface to 500 hPa, so
the absolute values lie below the full column. Anomalies, correlations and
drifts are therefore the main measures; the mean difference is reported with
that limit. ERA5 assimilates radiosondes and is not independent of them, and the
two satellite records use the same instruments: the triple collocation errors
are indications, not independent estimates.

Usage: python -m owcc.radiosondes  (with whatever station files are on disk)
"""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd

from owcc import grid, series, vapour
from owcc.download import RAW, ROOT, done

OUT = ROOT / "outputs" / "radiosondes"
CACHE = ROOT / "data" / "processed" / "igra"
SELECTION = ROOT / "data" / "igra_selection.json"
FIRST, LAST = 1988, 2020
MIN_SOUNDINGS = 15  # per month
MIN_MONTHS = 120  # per station
RADIUS = 1.5  # degrees: record cells around a station


def parse_headers(lines) -> pd.DataFrame:
    """Time and precipitable water (mm) of every sounding header in a derived file."""
    rows = []
    for line in lines:
        if not line.startswith("#"):
            continue
        value = int(line[37:43])
        if value < 0 or value > 10000:
            continue
        year = int(line[13:17])
        if FIRST <= year <= LAST:
            rows.append((year, int(line[18:20]), value / 100.0))
    return pd.DataFrame(rows, columns=["year", "month", "pw"])


def monthly_means(soundings: pd.DataFrame) -> pd.Series:
    grouped = soundings.groupby(["year", "month"])["pw"]
    mean = grouped.mean()[grouped.count() >= MIN_SOUNDINGS]
    index = pd.to_datetime({"year": mean.index.get_level_values(0),
                            "month": mean.index.get_level_values(1), "day": 1})
    return pd.Series(mean.to_numpy(), index=pd.DatetimeIndex(index), name="pw")


def station_series(station: str) -> pd.Series:
    path = CACHE / f"{station}.csv"
    source = RAW / "igra" / f"{station}-drvd.txt.zip"
    if path.exists() and path.stat().st_mtime >= source.stat().st_mtime:
        table = pd.read_csv(path, parse_dates=["month"], index_col="month")
        return table["pw"]
    with zipfile.ZipFile(source) as archive, archive.open(archive.namelist()[0]) as raw:
        result = monthly_means(parse_headers(io.TextIOWrapper(raw, encoding="ascii")))
    CACHE.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index_label="month")
    return result


def around(field: np.ndarray, lat: float, lon: float) -> np.ndarray:
    """Monthly mean of the valid cells within RADIUS degrees of a station."""
    rows = np.abs(grid.LAT - lat) <= RADIUS
    columns = np.abs((grid.LON - lon + 180) % 360 - 180) <= RADIUS
    part = field[:, rows][:, :, columns].reshape(field.shape[0], -1)
    count = np.isfinite(part).sum(axis=1)
    total = np.where(np.isfinite(part), part, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def triple_collocation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> list[float]:
    """Error standard deviations of three series with mutually independent errors."""
    cov = np.cov(np.vstack([a, b, c]))
    variances = [cov[i, i] - cov[i, j] * cov[i, k] / cov[j, k]
                 for i, j, k in ((0, 1, 2), (1, 0, 2), (2, 0, 1))]
    return [float(np.sqrt(v)) if v > 0 else float("nan") for v in variances]


def compare_station(station: dict, sonde: pd.Series, cube, time: pd.DatetimeIndex):
    years = (time.year + (time.month - 0.5) / 12).to_numpy()
    reference = sonde.reindex(time).to_numpy()
    records = {name: around(cube[name].values, station["lat"], station["lon"])
               for name in vapour.RECORDS}
    shared = np.isfinite(reference)
    for values in records.values():
        shared &= np.isfinite(values)
    if shared.sum() < MIN_MONTHS:
        return [], []
    base = (1991, 2020)
    masked = {name: np.where(shared, v, np.nan) for name, v in records.items()}
    masked["radiosonde"] = np.where(shared, reference, np.nan)
    departure = {n: series.anomalies(v[:, None], time, base)[:, 0] for n, v in masked.items()}
    keep = np.logical_and.reduce([np.isfinite(v) for v in departure.values()])
    common = {"station": station["id"], "name": station["name"], "lat": station["lat"],
              "lon": station["lon"], "months": int(keep.sum())}
    rows = []
    for name in vapour.RECORDS:
        gap = departure[name] - departure["radiosonde"]
        drift = series.trend(gap, years)
        rows.append({**common, "record": name,
                     "mean_difference": float(np.nanmean(masked[name] - masked["radiosonde"])),
                     "anomaly_rmsd": float(np.sqrt(np.mean(gap[keep] ** 2))),
                     "correlation": float(np.corrcoef(departure[name][keep],
                                                      departure["radiosonde"][keep])[0, 1]),
                     "drift_per_decade": drift["per_decade"], "drift_low": drift["low"],
                     "drift_high": drift["high"]})
    errors = []
    for satellite in ("hoaps", "remss"):
        values = triple_collocation(departure[satellite][keep], departure["radiosonde"][keep],
                                    departure["era5"][keep])
        errors.append({**common, "triplet": f"{satellite}, radiosonde, era5",
                       "error_satellite": values[0], "error_radiosonde": values[1],
                       "error_era5": values[2]})
    return rows, errors


def main() -> int:
    cube = vapour.build_cube()
    time = pd.DatetimeIndex(cube["time"].values)
    rows, errors, used = [], [], []
    for station in json.loads(SELECTION.read_text(encoding="utf-8")):
        if not done(f"igra/{station['id']}-drvd.txt.zip"):
            continue
        found, collocated = compare_station(station, station_series(station["id"]), cube, time)
        rows += found
        errors += collocated
        used.append(station["id"])
        print(f"{station['id']} {station['name']}: {'used' if found else 'too few months'}",
              flush=True)
    if not rows:
        raise RuntimeError("no station with enough common months")
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "stations.csv", index=False, float_format="%.5g")
    pd.DataFrame(errors).to_csv(OUT / "triple_collocation.csv", index=False, float_format="%.5g")
    summary = table.groupby("record")[["mean_difference", "anomaly_rmsd", "correlation",
                                       "drift_per_decade"]].median()
    summary["stations"] = table.groupby("record").size()
    summary.to_csv(OUT / "summary.csv", float_format="%.5g")
    print(summary.to_string())
    print(pd.DataFrame(errors).groupby("triplet")[
        ["error_satellite", "error_radiosonde", "error_era5"]].median().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
