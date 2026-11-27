"""Simulated against measured brightness temperatures, and a simplified 1D-Var.

The operational HOAPS retrieval of water vapour and wind is a one dimensional
variational method with the RTTOV model. This module shows the same logic on a
small scale with open tools; it is not that retrieval.

Matchups: SSMIS F16 brightness temperatures (19V, 19H, 22V, 37V, 37H) of ocean
pixels 0.5 to 2.5 degrees from an island radiosonde station, within three hours
of the launch, without strong cloud or rain.

Forward model: PyRTlib (non-scattering) with one cloud layer from 1 to 2 km, a
flat sea after Klein and Swift (1977) that also reflects the sky radiation, and a
correction per channel that is linear in wind speed. The correction and the error covariance of the observations
are fitted on 2008, using the radiosonde profile and ERA5 wind and cloud water.

1D-Var: the state is two factors on the humidity profile (below and above 2 km),
wind speed and cloud water. The background is the mean profile of the station and
calendar month in 2000-2007, so no information of the verifying sounding enters.
Temperature comes from the background and is not retrieved. 2009 and 2015 are
used for verification only; nothing is tuned on them.

Usage: python -m owcc.onedvar  (after owcc.vapour, owcc.radiosondes and owcc.retrieval)
"""

from __future__ import annotations

import io
import json
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from owcc import forward, grid, radiosondes, retrieval, vapour
from owcc.download import RAW, ROOT, done

OUT = ROOT / "outputs" / "onedvar"
CACHE = ROOT / "data" / "processed" / "onedvar"
CHANNELS = retrieval.LOW  # 91 GHz is missing on part of the sample days
FREQUENCIES = np.array([19.35, 22.235, 37.0])
COLUMN = {"19v": 0, "19h": 0, "22v": 1, "37v": 2, "37h": 2}
# heights in km; 1 and 2 km are the cloud boundaries
LEVELS = np.array([0, .1, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8,
                   9, 10, 11, 12, 13, 14, 15, 17.5, 20, 22.5, 25, 30, 35, 40, 45, 50], float)
CLOUD = (1.0, 2.0)
SPLIT = 2.0  # km: boundary between the two humidity factors
BACKGROUND_YEARS = range(2000, 2008)
TRAIN_YEAR, TEST_YEARS = 2008, (2009, 2015)
RING = (0.5, 2.5)  # degrees from the station: leaves out land in the footprint
WINDOW = 3.0  # hours between launch and overpass
MIN_PIXELS = 20
CLEAR = 40.0  # K: smallest 37V - 37H difference accepted
STEPS = np.array([0.05, 0.05, 0.02])  # finite differences: two humidity factors, cloud water
LOWER = np.array([-2.0, -2.0, 0.0, 0.0])
UPPER = np.array([1.5, 1.5, 30.0, 1.0])
ITERATIONS = 6
WORKERS = 3


# --- radiosonde profiles -----------------------------------------------------

def read_level(line: str) -> tuple[float, float, float, float]:
    """Pressure (hPa), height (km), temperature (K), relative humidity (0-1)."""
    pressure, height = int(line[0:7]), int(line[16:23])
    temperature, vapour_p, saturation = int(line[24:31]), int(line[72:79]), int(line[80:87])
    good = pressure > 0 and height > -999 and temperature > 0
    humidity = vapour_p / saturation if vapour_p >= 0 and saturation > 0 else np.nan
    return (pressure / 100.0 if good else np.nan, height / 1000.0 if good else np.nan,
            temperature / 10.0 if good else np.nan, humidity)


def standard(latitude: float, month: int):
    """Height, pressure, temperature and humidity of the matching standard atmosphere."""
    summer = (4 <= month <= 9) == (latitude >= 0)
    if abs(latitude) < 30:
        name = "TROPICAL"
    else:
        zone = "MIDLATITUDE" if abs(latitude) < 55 else "SUBARCTIC"
        name = f"{zone}_{'SUMMER' if summer else 'WINTER'}"
    return forward.atmosphere(name)


def on_levels(levels: np.ndarray, reference) -> np.ndarray | None:
    """One sounding on LEVELS as (pressure, temperature, humidity), or None if too short.

    Humidity must reach 7 km and temperature 12 km; above the sounding the
    standard atmosphere is used.
    """
    p, z, t, rh = levels[np.isfinite(levels[:, 0])].T
    order = np.argsort(z)
    p, z, t, rh = p[order], z[order], t[order], rh[order]
    z, keep = np.unique(z, return_index=True)
    p, t, rh = p[keep], t[keep], rh[keep]
    wet = np.isfinite(rh)
    if z.size < 12 or wet.sum() < 10 or z[0] > 0.3 or z[-1] < 12 or z[wet][-1] < 7:
        return None
    sz, sp, st, srh = reference
    temperature = np.where(LEVELS <= z[-1], np.interp(LEVELS, z, t), np.interp(LEVELS, sz, st))
    inside = LEVELS <= z[-1]
    pressure = np.exp(np.interp(LEVELS, z, np.log(p)))
    scale = p[-1] / np.exp(np.interp(z[-1], sz, np.log(sp)))
    pressure = np.where(inside, pressure, scale * np.exp(np.interp(LEVELS, sz, np.log(sp))))
    humidity = np.where(LEVELS <= z[wet][-1], np.interp(LEVELS, z[wet], rh[wet]),
                        np.interp(LEVELS, sz, srh))
    if np.any(np.diff(pressure) >= 0):
        return None
    return np.stack([pressure, temperature, np.clip(humidity, 0.0, 1.0)])


def wanted_date(year: int, month: int, day: int, sample: set) -> bool:
    return year in BACKGROUND_YEARS or (year, month, day) in sample


def station_profiles(station: dict, sample: set) -> dict:
    """Background climatology of a station and its soundings on the sample days."""
    cache = CACHE / f"{station['id']}.npz"
    if cache.exists():
        with np.load(cache) as stored:
            return dict(stored)
    path = RAW / "igra" / f"{station['id']}-drvd.txt.zip"
    references = {m: standard(station["lat"], m) for m in range(1, 13)}
    total = np.zeros((12, 3, LEVELS.size))
    count = np.zeros(12)
    keys, soundings = [], []
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as raw:
        header, levels = None, []

        def finish():
            if header is None or len(levels) < 12:
                return
            year, month, day, hour = header
            profile = on_levels(np.array(levels), references[month])
            if profile is None:
                return
            if year in BACKGROUND_YEARS:
                values = profile.copy()
                values[0] = np.log(values[0])
                total[month - 1] += values
                count[month - 1] += 1
            else:
                keys.append(header)
                soundings.append(profile)

        for line in io.TextIOWrapper(raw, encoding="ascii"):
            if line.startswith("#"):
                finish()
                year, month, day, hour = (int(line[13:17]), int(line[18:20]),
                                          int(line[21:23]), int(line[24:26]))
                use = hour <= 23 and wanted_date(year, month, day, sample)
                header, levels = (year, month, day, hour) if use else None, []
            elif header is not None:
                levels.append(read_level(line))
        finish()
    background = np.full((12, 3, LEVELS.size), np.nan)
    enough = count >= 30
    background[enough] = total[enough] / count[enough, None, None]
    background[:, 0] = np.exp(background[:, 0])
    result = {"background": background, "keys": np.array(keys, int).reshape(-1, 4),
              "soundings": np.array(soundings).reshape(-1, 3, LEVELS.size)}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"tmp_{station['id']}.npz", **result)
    (CACHE / f"tmp_{station['id']}.npz").replace(cache)
    return result


# --- matchups ----------------------------------------------------------------

def ring(station: dict, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Cells between the two radii of RING around a station (distance on a local plane)."""
    north = lat[:, None] - station["lat"]
    east = ((lon[None, :] - station["lon"] + 180) % 360 - 180) * np.cos(
        np.deg2rad(station["lat"]))
    distance = np.hypot(north, east)
    return (distance >= RING[0]) & (distance <= RING[1])


def overpass(blocks: dict[str, np.ndarray], offset: np.ndarray, hour: float) -> dict | None:
    """Mean of the clear pixels within WINDOW hours of the launch."""
    use = np.isfinite(offset) & (np.abs(offset - hour) <= WINDOW)
    for values in blocks.values():
        use &= np.isfinite(values)
    use &= (blocks["37v"] - blocks["37h"]) >= CLEAR
    if use.sum() < MIN_PIXELS:
        return None
    return {**{name: float(values[use].mean()) for name, values in blocks.items()},
            "pixels": int(use.sum()),
            "time_difference": float(np.mean(offset[use] - hour))}


def match_day(day, stations: list[dict], profiles: dict, cube, sst: xr.DataArray) -> list[dict]:
    tb_path = RAW / "tb" / f"CSU_SSMIS_FCDR-GRID_V02R00_F16_D{day:%Y%m%d}.nc"
    ocean = np.squeeze(np.isfinite(cube["hoaps"].sel(time=f"{day:%Y-%m}-01").values))
    surface = sst.sel(valid_time=f"{day:%Y-%m}-01").squeeze().values
    sst_lat, sst_lon = sst["latitude"].values, sst["longitude"].values
    rows = []
    with xr.open_dataset(tb_path, decode_times=False) as tb, \
            xr.open_dataset(RAW / "arco" / f"era5_{day:%Y%m%d}.nc") as reference:
        reference = reference.load()
        lat, lon = tb["lat"].values, tb["lon"].values
        signed = (lon + 180) % 360 - 180
        for station in stations:
            stored = profiles[station["id"]]
            found = [(i, k) for i, k in enumerate(stored["keys"])
                     if tuple(k[:3]) == (day.year, day.month, day.day)]
            if not found:
                continue
            area = ring(station, lat, signed)
            coarse = ring(station, grid.LAT, grid.LON) & ocean
            if not coarse.any():
                continue
            row_cells = np.clip(((lat + 90) // 1).astype(int), 0, 179)
            column_cells = ((signed + 180) // 1).astype(int) % 360
            area &= ocean[row_cells[:, None], column_cells[None, :]]
            rows_index = np.flatnonzero(area.any(axis=1))
            columns_index = np.flatnonzero(area.any(axis=0))
            if rows_index.size == 0:
                continue
            select = {"lat": rows_index, "lon": columns_index}
            inside = area[np.ix_(rows_index, columns_index)]
            near = ring(station, sst_lat, (sst_lon + 180) % 360 - 180)
            water = surface[near]
            water = water[np.isfinite(water)]
            if water.size == 0:
                continue
            swath = []
            for direction in ("asc", "dsc"):
                offset = tb[f"time_offset_{direction}"].isel(select).values
                blocks = {c: np.where(inside, tb[f"fcdr_tb{c}_{direction}"].isel(select).values,
                                      np.nan) for c in CHANNELS}
                incidence = tb[f"eia_19v_{direction}"].isel(select).values
                swath.append((offset, blocks, np.where(inside, incidence, np.nan)))
            for index, key in found:
                hour = float(key[3])
                candidates = []
                for offset, blocks, incidence in swath:
                    mean = overpass(blocks, offset, hour)
                    if mean is not None:
                        use = np.isfinite(offset) & (np.abs(offset - hour) <= WINDOW)
                        mean["incidence"] = float(np.nanmean(np.where(use, incidence, np.nan)))
                        candidates.append(mean)
                if not candidates:
                    continue
                best = min(candidates, key=lambda m: abs(m["time_difference"]))
                step = reference.sel(hour=reference["hour"].values[
                    np.argmin(np.abs(reference["hour"].values - hour))])
                wind = np.hypot(step["u10"].values, step["v10"].values)[coarse]
                rows.append({"station": station["id"], "year": day.year, "month": day.month,
                             "day": day.day, "hour": int(hour), "sounding": int(index),
                             "sst": float(water.mean()),
                             "era5_wind": float(wind.mean()),
                             "era5_cloud_water": float(step["tclw"].values[coarse].mean()),
                             "era5_vapour": float(step["tcwv"].values[coarse].mean()), **best})
    return rows


# --- forward model -----------------------------------------------------------

def atmosphere_terms(profile: np.ndarray, cloud_water: float, incidence: float):
    """Brightness temperature at the three frequencies for surface emissivity 0 and 1,
    and the transmission of the slant path."""
    from pyrtlib.tb_spectrum import TbCloudRTE

    pressure, temperature, humidity = profile
    density = np.where((LEVELS >= CLOUD[0]) & (LEVELS <= CLOUD[1]),
                       max(cloud_water, 0.0) / (CLOUD[1] - CLOUD[0]), 0.0)  # g m-3
    result = []
    for value in (0.0, 1.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = TbCloudRTE(LEVELS, pressure, temperature, humidity, FREQUENCIES,
                               angles=np.array([90.0 - incidence]), from_sat=True, cloudy=True)
            model.init_absmdl("R19SD")
            model.satellite = True
            model.emissivity = np.full(FREQUENCIES.size, value)
            model.init_cloudy(np.array([[CLOUD[0]], [CLOUD[1]]]), np.zeros_like(density), density)
            result.append(model.execute())
    depth = sum(result[0][name].to_numpy(dtype=float)
                for name in ("tauwet", "taudry", "tauliq"))
    transmission = np.exp(-depth)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sky = forward.downwelling(LEVELS, pressure, temperature, humidity, FREQUENCIES, incidence,
                                  (np.array([[CLOUD[0]], [CLOUD[1]]]), density))
    # a surface with emissivity 0 reflects the whole sky radiation
    dark = result[0]["tbtotal"].to_numpy(dtype=float) + transmission * sky
    return dark, result[1]["tbtotal"].to_numpy(dtype=float), transmission


def simulate(profile: np.ndarray, cloud_water: float, sst: float, incidence: float) -> np.ndarray:
    """Brightness temperatures of CHANNELS over a flat sea at the temperature `sst`.

    The library takes the lowest air temperature for the surface; the emission term
    is moved to the sea temperature with the transmission of the path. The result is
    linear in the emissivity.
    """
    dark, bright, transmission = atmosphere_terms(profile, cloud_water, incidence)
    air = profile[1, 0]
    values = []
    for channel in CHANNELS:
        column = COLUMN[channel]
        e = forward.emissivity(FREQUENCIES[column], sst, channel[-1], incidence)
        values.append(dark[column] + e * (bright[column] - dark[column])
                      + e * (sst - air) * transmission[column])
    return np.array(values)


def perturbed(background: np.ndarray, low: float, high: float) -> np.ndarray:
    factor = np.exp(np.where(LEVELS < SPLIT, low, high))
    result = background.copy()
    result[2] = np.clip(background[2] * factor, 0.0, 1.0)
    return result


def column_vapour(profile: np.ndarray, mask: np.ndarray | None = None) -> float:
    pressure, temperature, humidity = profile
    humidity = humidity if mask is None else np.where(mask, humidity, 0.0)
    return forward.column_water(LEVELS, temperature, pressure, humidity)


# --- retrieval ---------------------------------------------------------------

def one_dvar(observed: np.ndarray, background: np.ndarray, prior: np.ndarray,
             prior_cov: np.ndarray, error_cov: np.ndarray, offset: np.ndarray,
             slope: np.ndarray, model) -> dict:
    """Gauss-Newton iteration; `model(low, high, cloud_water)` gives the flat-sea values."""
    r_inverse = np.linalg.inv(error_cov)
    b_inverse = np.linalg.inv(prior_cov)
    x = prior.copy()
    converged = False
    for iteration in range(1, ITERATIONS + 1):
        base = model(x[0], x[1], x[3])
        jacobian = np.zeros((observed.size, 4))
        for column, step, position in zip((0, 1, 3), STEPS, range(3)):
            moved = x.copy()
            moved[column] += step
            jacobian[:, column] = (model(moved[0], moved[1], moved[3]) - base) / step
        jacobian[:, 2] = slope
        simulated = base + offset + slope * x[2]
        hessian = jacobian.T @ r_inverse @ jacobian + b_inverse
        gradient = jacobian.T @ r_inverse @ (observed - simulated) - b_inverse @ (x - prior)
        change = np.linalg.solve(hessian, gradient)
        new = np.clip(x + change, LOWER, UPPER)
        small = float(change @ hessian @ change) < 0.1
        x = new
        if small:
            converged = True
            break
    covariance = np.linalg.inv(hessian)
    residual = observed - (model(x[0], x[1], x[3]) + offset + slope * x[2])
    return {"state": x, "covariance": covariance, "converged": converged,
            "iterations": iteration, "cost": float(residual @ r_inverse @ residual)}


def retrieve_one(task: dict) -> dict:
    background = task["background"]

    def model(low, high, cloud):
        return simulate(perturbed(background, low, high), cloud, task["sst"], task["incidence"])

    result = one_dvar(task["observed"], background, task["prior"], task["prior_cov"],
                      task["error_cov"], task["offset"], task["slope"], model)
    x = result["state"]
    value = column_vapour(perturbed(background, x[0], x[1]))
    derivative = np.zeros(4)
    for column in (0, 1):
        moved = x.copy()
        moved[column] += STEPS[column]
        derivative[column] = (column_vapour(perturbed(background, moved[0], moved[1]))
                              - value) / STEPS[column]
    return {"row": task["row"], "onedvar_vapour": value,
            "onedvar_sigma": float(np.sqrt(derivative @ result["covariance"] @ derivative)),
            "onedvar_wind": float(x[2]), "onedvar_cloud_water": float(x[3]),
            "converged": result["converged"], "iterations": result["iterations"],
            "cost": result["cost"]}


def simulate_one(task: dict) -> tuple[int, np.ndarray]:
    return task["row"], simulate(task["profile"], task["cloud_water"], task["sst"],
                                 task["incidence"])


def statistical(table: pd.DataFrame, cube) -> np.ndarray:
    """The regression retrieval of owcc.retrieval (chosen model, no 91 GHz) on the matchups."""
    summary = json.loads((ROOT / "outputs" / "retrieval" / "summary.json").read_text("utf-8"))
    name = summary["channel_sets"]["without_91ghz"]["chosen"]["water_vapour"]
    features = retrieval.FEATURE_SETS["without_91ghz"]
    days = [d for d in retrieval.available_days() if d.year == TRAIN_YEAR]
    train = pd.concat([retrieval.day_tables(d, cube)["state"] for d in days], ignore_index=True)
    train = retrieval.subsample(train.dropna(subset=features + ["water_vapour"]), retrieval.SAMPLE)
    model = retrieval.regressors()[name]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Stochastic Optimizer")
        model.fit(train[features].to_numpy(), train["water_vapour"].to_numpy())
    inputs = table[[*CHANNELS, "incidence"]].to_numpy()
    return model.predict(inputs)


def scores(truth: np.ndarray, estimate: np.ndarray) -> dict:
    return retrieval.scores(np.asarray(truth, float), np.asarray(estimate, float))


def build_matchups(cube) -> tuple[pd.DataFrame, dict]:
    days = retrieval.available_days()
    sample = {(d.year, d.month, d.day) for d in days}
    stations = [s for s in json.loads(radiosondes.SELECTION.read_text(encoding="utf-8"))
                if done(f"igra/{s['id']}-drvd.txt.zip")]
    profiles = {}
    for station in stations:
        profiles[station["id"]] = station_profiles(station, sample)
        print(f"profiles {station['name']}: {len(profiles[station['id']]['keys'])} on sample days",
              flush=True)
    path = CACHE / "matchups.csv"
    if path.exists():
        return pd.read_csv(path), profiles
    rows = []
    with xr.open_dataset(RAW / "era5_tcwv_wind_sst_1988_2020.nc") as data:
        sst = data["sst"]
        for day in days:
            rows += match_day(day, stations, profiles, cube, sst)
            print(f"matched {day}: {len(rows)} so far", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table, profiles


def main() -> int:
    cube = vapour.build_cube()
    table, profiles = build_matchups(cube)
    truth_profiles = [profiles[r.station]["soundings"][r.sounding] for r in table.itertuples()]
    backgrounds = [profiles[r.station]["background"][r.month - 1] for r in table.itertuples()]
    usable = np.array([np.isfinite(b).all() for b in backgrounds])
    table = table[usable].reset_index(drop=True)
    truth_profiles = [p for p, u in zip(truth_profiles, usable) if u]
    backgrounds = [b for b, u in zip(backgrounds, usable) if u]
    table["sonde_vapour"] = [column_vapour(p) for p in truth_profiles]
    table["background_vapour"] = [column_vapour(b) for b in backgrounds]
    train = (table["year"] == TRAIN_YEAR).to_numpy()
    print(f"matchups: {len(table)}, training {train.sum()}, test {(~train).sum()}", flush=True)
    if train.sum() < 60 or (~train).sum() < 60:
        raise RuntimeError("too few matchups")
    tasks = [{"row": i, "profile": truth_profiles[i], "cloud_water": table["era5_cloud_water"][i],
              "sst": table["sst"][i], "incidence": table["incidence"][i]}
             for i in range(len(table))]
    with ProcessPoolExecutor(WORKERS) as pool:
        simulated = dict(pool.map(simulate_one, tasks, chunksize=4))
    simulated = np.array([simulated[i] for i in range(len(table))])
    observed = table[list(CHANNELS)].to_numpy()
    departure = observed - simulated
    design = np.column_stack([np.ones(len(table)), table["era5_wind"]])
    # fit twice: soundings far from the first fit (cloud, land, bad profile) are left out
    keep = train.copy()
    for _ in range(2):
        coefficients = np.linalg.lstsq(design[keep], departure[keep], rcond=None)[0]
        residual = departure - design @ coefficients
        spread = 1.4826 * np.median(np.abs(residual[train] - np.median(residual[train], axis=0)),
                                    axis=0)
        keep = train & (np.abs(residual) <= 3 * spread).all(axis=1)
    offset, slope = coefficients
    error_cov = np.cov(residual[keep].T)
    low = LEVELS < SPLIT
    factors = np.array([[np.log(column_vapour(p, m) / column_vapour(b, m)) for m in (low, ~low)]
                        for p, b in zip(truth_profiles, backgrounds)])
    prior = np.array([0.0, 0.0, table.loc[train, "era5_wind"].mean(),
                      table.loc[train, "era5_cloud_water"].mean()])
    prior_std = np.array([factors[train, 0].std(), factors[train, 1].std(),
                          table.loc[train, "era5_wind"].std(),
                          table.loc[train, "era5_cloud_water"].std()])
    prior_cov = np.diag(prior_std ** 2)
    between = np.cov(factors[train].T)[0, 1]
    prior_cov[0, 1] = prior_cov[1, 0] = between
    departures = []
    for name, use in (("training 2008", train), ("test 2009 and 2015", ~train)):
        for column, channel in enumerate(CHANNELS):
            departures.append({
                "sample": name, "channel": channel, "n": int(use.sum()),
                "mean_before": float(departure[use, column].mean()),
                "std_before": float(departure[use, column].std()),
                "mean_after": float(residual[use, column].mean()),
                "std_after": float(residual[use, column].std()),
                "wind_slope_k_per_m_s": float(slope[column]),
                "offset_k": float(offset[column])})
    OUT.mkdir(parents=True, exist_ok=True)
    departures = pd.DataFrame(departures)
    departures.to_csv(OUT / "departures.csv", index=False, float_format="%.5g")
    print(departures.to_string(index=False, float_format=lambda v: f"{v:.2f}"), flush=True)
    tasks = [{"row": i, "background": backgrounds[i], "observed": observed[i], "prior": prior,
              "prior_cov": prior_cov, "error_cov": error_cov, "offset": offset, "slope": slope,
              "sst": table["sst"][i], "incidence": table["incidence"][i]}
             for i in np.flatnonzero(~train)]
    results = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for number, item in enumerate(pool.map(retrieve_one, tasks), 1):
            results.append(item)
            if number % 50 == 0:
                print(f"retrieved {number} of {len(tasks)}", flush=True)
    found = pd.DataFrame(results).set_index("row")
    test = table.loc[found.index].join(found)
    test["statistical_vapour"] = statistical(test, cube)
    test.to_csv(OUT / "test_retrievals.csv", index=False, float_format="%.5g")
    # a retrieval is accepted if it converged and explains the measurement
    limit = len(CHANNELS) * 2
    accepted = test["converged"] & (test["cost"] <= limit)
    rows = []
    for subset, use in (("all", np.ones(len(test), bool)), ("accepted by 1D-Var", accepted)):
        for year in (*TEST_YEARS, "both"):
            part = test[use & ((test["year"] == year) if year != "both" else True)]
            for method in ("background", "onedvar", "statistical", "era5"):
                rows.append({"subset": subset, "year": str(year), "method": method,
                             **scores(part["sonde_vapour"], part[f"{method}_vapour"])})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv", index=False, float_format="%.5g")
    error = test.loc[accepted, "onedvar_vapour"] - test.loc[accepted, "sonde_vapour"]
    summary = {
        "matchups": int(len(table)), "training": int(train.sum()),
        "training_used_in_fit": int(keep.sum()), "test": int(len(test)),
        "stations": int(table["station"].nunique()),
        "converged": int(test["converged"].sum()), "accepted": int(accepted.sum()),
        "cost_limit": limit,
        "prior_std": {k: float(v) for k, v in zip(
            ("humidity_low", "humidity_high", "wind", "cloud_water"), prior_std)},
        "median_stated_sigma": float(test.loc[accepted, "onedvar_sigma"].median()),
        "share_within_one_stated_sigma": float(
            np.mean(np.abs(error) <= test.loc[accepted, "onedvar_sigma"])),
        "wind_rmsd_against_era5": float(np.sqrt(np.mean(
            (test.loc[accepted, "onedvar_wind"] - test.loc[accepted, "era5_wind"]) ** 2))),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True, sharey=True)
    top = float(test["sonde_vapour"].max()) + 3
    for axis, (method, title) in zip(axes, (("background", "background (climatology)"),
                                            ("onedvar", "simplified 1D-Var"),
                                            ("statistical", "regression on ERA5"))):
        part = test[accepted]
        axis.scatter(part["sonde_vapour"], part[f"{method}_vapour"], s=8)
        axis.plot([0, top], [0, top], color="black", linewidth=0.8)
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("radiosonde (kg m$^{-2}$)")
    axes[0].set_ylabel("estimate (kg m$^{-2}$)")
    figure.suptitle("Water vapour at island stations, 2009 and 2015", fontsize=10)
    figure.tight_layout()
    figure.savefig(OUT / "vapour_scatter.png", dpi=130)
    plt.close(figure)
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
