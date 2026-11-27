"""Where the drift against the island radiosondes comes from.

Three questions per station:

1. Is the drift shared? If HOAPS, ERA5 and RSS all drift against the same sonde by
   a similar amount, while they hardly drift against each other, the drift sits
   in the station series or in the difference between a point and an area.
2. Do documented changes of the station explain it? The IGRA station history
   lists new sonde types, humidity algorithms, corrections and equipment. The
   difference RSS minus sonde (RSS uses no radiosondes) is fitted with a step at
   every documented change, with and without a linear drift.
3. Did the sampling change? The share of daytime soundings and the number of
   soundings per month are compared between the first and the last years.

A fit with many steps can absorb a real drift, so the same fit with steps at
random dates is run as a control. Nothing here corrects the station data.

Usage: python -m owcc.drift  (after owcc.radiosondes)
"""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd

from owcc import radiosondes, series, vapour
from owcc.download import RAW, ROOT, done

OUT = ROOT / "outputs" / "drift"
HISTORY = RAW / "igra2-metadata.txt"
HISTORY_URL = ("https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/"
               "igra2-metadata.txt")
# changes that can move the measured humidity
EVENTS = ("CHANGE SONDE MODEL", "CHANGE RH SENSOR", "CHANGE RH ALGORITHM",
          "CHANGE RADIAT. CORR", "CHANGE DATA CUTOFF", "CHANGE COMPUTER",
          "CHANGE GROUND EQUIP", "STATION MOVED")
# groups of stations by the country code of the station identifier
NETWORKS = {"US Pacific islands": ("FMM", "PSM", "RMM", "AQM", "GQM"),
            "French stations in the Pacific": ("FPM",), "Japan": ("JAM",),
            "Australia and New Zealand": ("ASM", "NZM", "NFM", "CKM")}
MIN_SEGMENT = 6  # months between two steps; closer changes are merged
CONTROLS = 500


def parse_history(lines, stations: set[str]) -> pd.DataFrame:
    """Documented changes of the listed stations."""
    rows = []
    for line in lines:
        station = line[:11]
        if station not in stations:
            continue
        event = line[100:119].strip()
        year, month = int(line[84:88]), int(line[89:91])
        if event not in EVENTS or not 1 <= month <= 12:
            continue
        rows.append({"station": station, "month": pd.Timestamp(year, month, 1), "event": event,
                     "after": line[168:208].strip()})
    return pd.DataFrame(rows, columns=["station", "month", "event", "after"])


def step_columns(months: pd.DatetimeIndex, changes) -> list[np.ndarray]:
    """One column per change, skipping changes that leave a segment too short."""
    columns, last = [], 0
    for change in sorted(changes):
        position = int(np.searchsorted(months.values, np.datetime64(change)))
        if position - last >= MIN_SEGMENT and months.size - position >= MIN_SEGMENT:
            columns.append((np.arange(months.size) >= position).astype(float))
            last = position
    return columns


def fit(values: np.ndarray, years: np.ndarray, steps: list[np.ndarray],
        slope: bool = True) -> tuple[float, float]:
    """Least squares with steps; returns drift per decade and residual sum of squares."""
    design = [np.ones_like(years), *([years - years.mean()] if slope else []), *steps]
    design = np.vstack(design).T
    beta = np.linalg.lstsq(design, values, rcond=None)[0]
    residual = values - design @ beta
    return (float(10 * beta[1]) if slope else float("nan")), float(residual @ residual)


def with_steps(difference: pd.Series, changes, rng: np.random.Generator) -> dict:
    """Drift with steps at the documented changes, and the same with random dates."""
    months = pd.DatetimeIndex(difference.index)
    years = (months.year + (months.month - 0.5) / 12).to_numpy()
    values = difference.to_numpy()
    plain, plain_rss = fit(values, years, [])
    steps = step_columns(months, changes)
    result = {"drift": plain, "steps": len(steps), "drift_with_steps": plain}
    if not steps:
        return {**result, "residual_ratio": 1.0, "random_residual_ratio": float("nan"),
                "share_random_as_good": float("nan"), "random_drift_with_steps": float("nan")}
    adjusted, residual = fit(values, years, steps)
    drifts, residuals = [], []
    for _ in range(CONTROLS):
        chosen = rng.choice(np.arange(MIN_SEGMENT, months.size - MIN_SEGMENT), len(steps),
                            replace=False)
        random = step_columns(months, months[np.sort(chosen)])
        slope, rss = fit(values, years, random)
        drifts.append(slope)
        residuals.append(rss)
    return {**result, "drift_with_steps": adjusted, "residual_ratio": residual / plain_rss,
            "random_residual_ratio": float(np.median(residuals) / plain_rss),
            "share_random_as_good": float(np.mean(np.array(residuals) <= residual)),
            "random_drift_with_steps": float(np.median(drifts))}


def launch_times(station: str) -> pd.DataFrame:
    """Year, month and nominal hour (UTC) of every sounding with precipitable water."""
    path = RAW / "igra" / f"{station}-drvd.txt.zip"
    rows = []
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as raw:
        for line in io.TextIOWrapper(raw, encoding="ascii"):
            if line.startswith("#") and 0 <= int(line[37:43]) <= 10000:
                year, hour = int(line[13:17]), int(line[24:26])
                if radiosondes.FIRST <= year <= radiosondes.LAST and hour <= 23:
                    rows.append((year, int(line[18:20]), hour))
    return pd.DataFrame(rows, columns=["year", "month", "hour"])


def sampling(soundings: pd.DataFrame, lon: float) -> dict:
    """Daytime share (06 to 18 local solar time) and soundings per month, early and late."""
    local = (soundings["hour"] + lon / 15.0) % 24
    day = (local >= 6) & (local < 18)
    result = {}
    for label, use in (("early", soundings["year"] <= 1997), ("late", soundings["year"] >= 2011)):
        months = soundings[use].groupby(["year", "month"]).size()
        result[f"daytime_share_{label}"] = float(day[use].mean()) if use.any() else float("nan")
        result[f"soundings_per_month_{label}"] = (float(months.mean()) if len(months)
                                                  else float("nan"))
    return result


def station_differences(station: dict, cube, time: pd.DatetimeIndex) -> pd.DataFrame | None:
    """Monthly anomaly differences record minus sonde, on the months all share."""
    sonde = radiosondes.station_series(station["id"]).reindex(time).to_numpy()
    records = {n: radiosondes.around(cube[n].values, station["lat"], station["lon"])
               for n in vapour.RECORDS}
    shared = np.isfinite(sonde) & np.logical_and.reduce(
        [np.isfinite(v) for v in records.values()])
    if shared.sum() < radiosondes.MIN_MONTHS:
        return None
    records["radiosonde"] = sonde
    departure = pd.DataFrame({
        n: series.anomalies(np.where(shared, v, np.nan)[:, None], time, (1991, 2020))[:, 0]
        for n, v in records.items()}, index=time).dropna()
    return pd.DataFrame({n: departure[n] - departure["radiosonde"] for n in vapour.RECORDS})


def by_network(table: pd.DataFrame) -> pd.DataFrame:
    """Drift of the stations of each network, for the three records."""
    rows = []
    for network, prefixes in NETWORKS.items():
        part = table[table["station"].str.startswith(prefixes)]
        if part.empty:
            continue
        row = {"network": network, "stations": int(len(part))}
        for name in vapour.RECORDS:
            row[f"median_drift_{name}"] = float(part[f"drift_{name}"].median())
        row["stations_positive_remss"] = int((part["drift_remss"] > 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame) -> dict:
    stepped = table[table["steps"] > 0]
    return {
        "stations": int(len(table)),
        "median_drift": {n: float(table[f"drift_{n}"].median()) for n in vapour.RECORDS},
        "correlation_of_station_drifts": {
            "hoaps_era5": float(table["drift_hoaps"].corr(table["drift_era5"])),
            "hoaps_remss": float(table["drift_hoaps"].corr(table["drift_remss"]))},
        "median_absolute_drift_between_records": {
            "hoaps_minus_era5": float((table["drift_hoaps"] - table["drift_era5"]).abs().median()),
            "hoaps_minus_remss": float(
                (table["drift_hoaps"] - table["drift_remss"]).abs().median())},
        "median_absolute_drift_to_sonde_hoaps": float(table["drift_hoaps"].abs().median()),
        "stations_with_documented_changes": int(len(stepped)),
        "median_drift_remss": float(stepped["drift"].median()),
        "median_drift_remss_with_documented_steps": float(stepped["drift_with_steps"].median()),
        "median_drift_remss_with_random_steps": float(
            stepped["random_drift_with_steps"].median()),
        "median_residual_ratio_documented": float(stepped["residual_ratio"].median()),
        "median_residual_ratio_random": float(stepped["random_residual_ratio"].median()),
        "stations_documented_better_than_95_percent_of_random": int(
            (stepped["share_random_as_good"] <= 0.05).sum()),
        "correlation_drift_with_change_of_daytime_share": float(table["drift_remss"].corr(
            table["daytime_share_late"] - table["daytime_share_early"])),
    }


def main() -> int:
    if not done("igra2-metadata.txt"):
        raise RuntimeError("station history missing")
    cube = vapour.build_cube()
    time = pd.DatetimeIndex(cube["time"].values)
    stations = json.loads(radiosondes.SELECTION.read_text(encoding="utf-8"))
    with HISTORY.open(encoding="latin-1") as handle:
        history = parse_history(handle, {s["id"] for s in stations})
    history = history[(history["month"] >= time[0]) & (history["month"] <= time[-1])]
    rng = np.random.default_rng(4)
    rows = []
    for station in stations:
        if not done(f"igra/{station['id']}-drvd.txt.zip"):
            continue
        differences = station_differences(station, cube, time)
        if differences is None:
            continue
        years = (differences.index.year + (differences.index.month - 0.5) / 12).to_numpy()
        drifts = {f"drift_{n}": series.trend(differences[n].to_numpy(), years)["per_decade"]
                  for n in vapour.RECORDS}
        changes = history[history["station"] == station["id"]]
        rows.append({"station": station["id"], "name": station["name"], **drifts,
                     **with_steps(differences["remss"], sorted(set(changes["month"])), rng),
                     **sampling(launch_times(station["id"]), station["lon"])})
        print(f"{station['id']} {station['name']}", flush=True)
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "stations.csv", index=False, float_format="%.4g")
    history[history["station"].isin(table["station"])].to_csv(OUT / "changes.csv", index=False)
    networks = by_network(table)
    networks.to_csv(OUT / "networks.csv", index=False, float_format="%.6g")
    print(networks.to_string(index=False))
    result = summarise(table)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(table[["name", "drift_hoaps", "drift_era5", "drift_remss", "steps",
                 "drift_with_steps", "share_random_as_good"]].to_string(
        index=False, float_format=lambda v: f"{v:.2f}"))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
