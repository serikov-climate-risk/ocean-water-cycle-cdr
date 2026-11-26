"""Statistical retrieval of water vapour, wind speed, cloud water and rain over the ocean.

Inputs are SSMIS brightness temperatures (F16, gridded fundamental climate data
record) in the seven channels that the older SSM/I also had. The reference is
ERA5 at the hour of the overpass, on the 1 degree grid. ERA5 is a model with its
own errors, and for rain and cloud water a weak reference: the scores measure
agreement with ERA5, not truth.

Years: 2008 for training, 2009 for the choice of the model, 2015 for the
independent test. The retrieval runs on the days that are on disk.

Two channel sets are fitted. The 91 GHz channels are missing on some days
(May to August 2015 in the sample), so a second retrieval without them shows
what is lost when a channel fails, and covers those days.

Usage: python -m owcc.retrieval
"""

from __future__ import annotations

import datetime as dt
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from owcc import grid, vapour
from owcc.download import RAW, ROOT, done

OUT = ROOT / "outputs" / "retrieval"
CACHE = ROOT / "data" / "processed" / "matchups_v2"
CHANNELS = ("19v", "19h", "22v", "37v", "37h", "91v", "91h")
LOW = ("19v", "19h", "22v", "37v", "37h")  # present on every sample day
FEATURE_SETS = {"seven_channels": [f"tb{c}" for c in CHANNELS] + ["incidence"],
                "without_91ghz": [f"tb{c}" for c in LOW] + ["incidence"]}
YEARS = {"train": 2008, "validation": 2009, "test": 2015}
TARGETS = {"water_vapour": "kg m-2", "wind_speed": "m s-1", "cloud_water": "kg m-2"}
MIN_DAYS = {"train": 6, "validation": 3, "test": 3}
MIN_PIXELS = 8  # of the 16 quarter degree pixels in a 1 degree cell
RAIN = 0.1  # mm per hour: threshold between rain and no rain
SAMPLE = 150_000  # training rows at most


def to_cells(field: np.ndarray) -> np.ndarray:
    """0.25 degree field (south first, from 0 east) as blocks of 1 degree cells."""
    shifted = np.roll(field, field.shape[1] // 2, axis=1)
    return shifted.reshape(180, 4, 360, 4).swapaxes(1, 2).reshape(180, 360, 16)


def cell_mean(blocks: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Mean of the pixels flagged `inside`; NaN where fewer than MIN_PIXELS remain."""
    use = inside & np.isfinite(blocks)
    count = use.sum(axis=2)
    total = np.where(use, blocks, 0.0).sum(axis=2)
    return np.where(count >= MIN_PIXELS, total / np.maximum(count, 1), np.nan)


def match_day(tb: xr.Dataset, reference: xr.Dataset, ocean: np.ndarray) -> dict[str, pd.DataFrame]:
    """Pairs of brightness temperatures and ERA5 within half an hour.

    ERA5 rain is the sum of the hour that ends at the time, so the rain pairs use
    overpasses inside that hour; the other quantities use overpasses within half an
    hour of the time.
    """
    tables: dict[str, list[pd.DataFrame]] = {"state": [], "rain": []}
    for direction in ("asc", "dsc"):
        offset = to_cells(tb[f"time_offset_{direction}"].values)
        channels = {f"tb{c}": to_cells(tb[f"fcdr_tb{c}_{direction}"].values) for c in CHANNELS}
        channels["incidence"] = to_cells(tb[f"eia_19v_{direction}"].values)
        needed = [f"tb{c}" for c in LOW] + ["incidence"]  # 91 GHz may be missing
        complete = np.logical_and.reduce([np.isfinite(channels[n]) for n in needed])
        for index, hour in enumerate(reference["hour"].values):
            windows = {"state": np.abs(offset - hour) <= 0.5,
                       "rain": (offset > hour - 1.0) & (offset <= hour)}
            for kind, window in windows.items():
                inside = window & complete
                means = {name: cell_mean(v, inside) for name, v in channels.items()}
                keep = ocean & np.isfinite(means["tb19v"])
                if not keep.any():
                    continue
                row, column = np.nonzero(keep)
                data = {name: v[keep].astype(np.float32) for name, v in means.items()}
                data["lat"], data["lon"] = grid.LAT[row], grid.LON[column]
                data["hour"] = np.full(row.size, hour)
                step = reference.isel(hour=index)
                if kind == "state":
                    data["water_vapour"] = step["tcwv"].values[keep]
                    data["wind_speed"] = np.hypot(step["u10"].values, step["v10"].values)[keep]
                    data["cloud_water"] = step["tclw"].values[keep]
                data["rain"] = 1000.0 * step["tp"].values[keep]
                tables[kind].append(pd.DataFrame(data))
    columns = {kind: [*(f"tb{c}" for c in CHANNELS), "incidence", "lat", "lon", "hour",
                      *(TARGETS if kind == "state" else ()), "rain"] for kind in tables}
    return {kind: pd.concat(parts, ignore_index=True) if parts
            else pd.DataFrame(columns=columns[kind]) for kind, parts in tables.items()}


def available_days() -> list[dt.date]:
    days = []
    for path in sorted((RAW / "arco").glob("era5_*.nc")):
        stamp = path.stem.split("_")[1]
        tb = f"tb/CSU_SSMIS_FCDR-GRID_V02R00_F16_D{stamp}.nc"
        if done(f"arco/{path.name}") and done(tb):
            days.append(dt.datetime.strptime(stamp, "%Y%m%d").date())
    return days


def day_tables(day: dt.date, cube: xr.Dataset) -> dict[str, pd.DataFrame]:
    paths = {kind: CACHE / f"{day:%Y%m%d}_{kind}.csv.gz" for kind in ("state", "rain")}
    if all(p.exists() for p in paths.values()):
        return {kind: pd.read_csv(p) for kind, p in paths.items()}
    # ocean cells without sea ice: valid in the HOAPS monthly mean of that month
    ocean = np.isfinite(cube["hoaps"].sel(time=f"{day:%Y-%m}-01").values)
    ocean = np.squeeze(ocean)
    tb_path = RAW / "tb" / f"CSU_SSMIS_FCDR-GRID_V02R00_F16_D{day:%Y%m%d}.nc"
    with xr.open_dataset(tb_path, decode_times=False) as tb, \
            xr.open_dataset(RAW / "arco" / f"era5_{day:%Y%m%d}.nc") as reference:
        if not np.isclose(tb["lat"][0], -89.875) or not np.isclose(tb["lon"][0], 0.125):
            raise ValueError(f"{tb_path.name}: unexpected grid")
        tables = match_day(tb, reference.load(), ocean)
    CACHE.mkdir(parents=True, exist_ok=True)
    for kind, path in paths.items():
        temporary = path.with_name("tmp_" + path.name)
        tables[kind].to_csv(temporary, index=False, float_format="%.5g")
        temporary.replace(path)
    return tables


def log_features(values: np.ndarray) -> np.ndarray:
    """Add log(295 - T) of every channel, the form used by classic retrievals."""
    channels = values[:, :-1]  # the last column is the incidence angle
    return np.hstack([values, np.log(np.clip(295.0 - channels, 1.0, None))])


def regressors(seed: int = 1) -> dict:
    return {
        "linear": make_pipeline(StandardScaler(), LinearRegression()),
        "log_ridge": make_pipeline(FunctionTransformer(log_features), StandardScaler(),
                                   Ridge(alpha=1e-3)),
        "boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08,
                                                  max_leaf_nodes=63, random_state=seed),
        "neural_net": make_pipeline(
            FunctionTransformer(log_features), StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 64), early_stopping=True, batch_size=512,
                         max_iter=120, random_state=seed)),
    }


def scores(truth: np.ndarray, estimate: np.ndarray) -> dict:
    error = estimate - truth
    return {"n": int(truth.size), "bias": float(error.mean()),
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "correlation": float(np.corrcoef(truth, estimate)[0, 1])}


def rain_scores(truth: np.ndarray, flagged: np.ndarray) -> dict:
    hit = int((truth & flagged).sum())
    miss = int((truth & ~flagged).sum())
    false = int((~truth & flagged).sum())
    return {"n": int(truth.size), "share_raining": float(truth.mean()),
            "probability_of_detection": hit / max(hit + miss, 1),
            "false_alarm_ratio": false / max(hit + false, 1),
            "critical_success_index": hit / max(hit + miss + false, 1)}


def subsample(table: pd.DataFrame, size: int, seed: int = 1) -> pd.DataFrame:
    return table.sample(size, random_state=seed) if len(table) > size else table


def regression(data: dict[str, pd.DataFrame], features: list[str]):
    results, models, estimates = [], {}, {}
    train = subsample(data["train"], SAMPLE)
    for target in TARGETS:
        fitted = {}
        for name, model in regressors().items():
            fitted[name] = model.fit(train[features].to_numpy(), train[target].to_numpy())
            for part in ("validation", "test"):
                table = data[part]
                value = fitted[name].predict(table[features].to_numpy())
                for subset, use in (("all", np.ones(len(table), bool)),
                                    ("without rain", table["rain"].to_numpy() < RAIN)):
                    results.append({"target": target, "model": name, "years": part,
                                    "subset": subset,
                                    **scores(table[target].to_numpy()[use], value[use])})
        constant = float(train[target].mean())
        for part in ("validation", "test"):
            truth = data[part][target].to_numpy()
            error = constant - truth
            results.append({"target": target, "model": "training mean", "years": part,
                            "subset": "all", "n": truth.size, "bias": float(error.mean()),
                            "rmse": float(np.sqrt(np.mean(error ** 2))), "correlation": np.nan})
        table = pd.DataFrame(results)
        choice = table[(table.target == target) & (table.years == "validation")
                       & (table.subset == "all") & (table.model != "training mean")]
        best = choice.sort_values("rmse").iloc[0]["model"]
        models[target] = (best, fitted[best])
        estimates[target] = fitted[best].predict(data["test"][features].to_numpy())
        print(f"{target}: chosen model {best}", flush=True)
    return results, models, estimates


def calibration_margin(truth: np.ndarray, low: np.ndarray, high: np.ndarray,
                       nominal: float) -> float:
    """Width to add on both sides so that `nominal` of the values lie inside.

    Conformalised quantile regression: the score of a value is how far it lies
    outside the interval (negative inside); the margin is the nominal quantile of
    the scores on data not used for fitting.
    """
    score = np.maximum(low - truth, truth - high)
    level = min(np.ceil((truth.size + 1) * nominal) / truth.size, 1.0)
    return float(np.quantile(score, level))


def interval(data: dict[str, pd.DataFrame], features: list[str],
             target: str = "water_vapour") -> dict:
    """80 % interval from quantile boosting, calibrated on the validation year.

    Coverage is reported for the independent test year before and after the
    calibration.
    """
    train = subsample(data["train"], SAMPLE)
    bounds = {}
    for quantile in (0.1, 0.9):
        model = HistGradientBoostingRegressor(loss="quantile", quantile=quantile, max_iter=300,
                                              learning_rate=0.08, max_leaf_nodes=63,
                                              random_state=1)
        model.fit(train[features].to_numpy(), train[target].to_numpy())
        for part in ("validation", "test"):
            bounds[(part, quantile)] = model.predict(data[part][features].to_numpy())
    margin = calibration_margin(data["validation"][target].to_numpy(),
                                bounds[("validation", 0.1)], bounds[("validation", 0.9)], 0.8)
    truth = data["test"][target].to_numpy()
    low, high = bounds[("test", 0.1)], bounds[("test", 0.9)]
    return {"target": target, "nominal": 0.8,
            "coverage_uncalibrated": float(np.mean((truth >= low) & (truth <= high))),
            "margin": margin,
            "coverage": float(np.mean((truth >= low - margin) & (truth <= high + margin))),
            "mean_width": float(np.mean(high - low) + 2 * margin)}


def rain(data: dict[str, pd.DataFrame], features: list[str]):
    def design(table: pd.DataFrame) -> np.ndarray:
        polarisation = [table[f"tb{c}v"] - table[f"tb{c}h"] for c in ("19", "37", "91")
                        if f"tb{c}v" in features]
        return np.column_stack([table[features].to_numpy(), *polarisation])

    train = subsample(data["train"], 2 * SAMPLE)
    truth = {name: data[name]["rain"].to_numpy() >= RAIN for name in data}
    classifiers = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                                   random_state=1),
    }
    results = []
    for name, model in classifiers.items():
        model.fit(design(train), train["rain"].to_numpy() >= RAIN)
        probability = model.predict_proba(design(data["validation"]))[:, 1]
        thresholds = np.linspace(0.05, 0.7, 27)
        best = max(thresholds, key=lambda t: rain_scores(
            truth["validation"], probability >= t)["critical_success_index"])
        for part in ("validation", "test"):
            flagged = model.predict_proba(design(data[part]))[:, 1] >= best
            results.append({"model": name, "years": part, "threshold": float(best),
                            **rain_scores(truth[part], flagged)})
    raining = train[train["rain"] >= RAIN]
    rate = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=1)
    rate.fit(design(raining), np.log(raining["rain"].to_numpy()))
    test = data["test"][truth["test"]]
    estimate = np.exp(rate.predict(design(test)))
    return results, {**scores(test["rain"].to_numpy(), estimate),
                     "unit": "mm per hour, raining cells only",
                     "mean_reference": float(test["rain"].mean()),
                     "mean_estimate": float(estimate.mean())}


def usable(parts: dict[str, pd.DataFrame], columns: list[str]) -> dict[str, pd.DataFrame]:
    """Rows with a value in every listed column."""
    return {name: table.dropna(subset=columns) for name, table in parts.items()}


def main() -> int:
    cube = vapour.build_cube()
    days = available_days()
    parts = {name: [d for d in days if d.year == year] for name, year in YEARS.items()}
    short = {n: len(v) for n, v in parts.items() if len(v) < MIN_DAYS[n]}
    if short:
        raise RuntimeError(f"too few days on disk: {short}, needed {MIN_DAYS}")
    tables = {name: [day_tables(d, cube) for d in value] for name, value in parts.items()}
    data = {}
    for kind in ("state", "rain"):
        data[kind] = {}
        for name, value in tables.items():
            filled = [t[kind] for t in value if len(t[kind])]
            data[kind][name] = pd.concat(filled, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    metrics, detections, summary = [], [], {
        "days": {n: len(v) for n, v in parts.items()}, "channel_sets": {}}
    for label, features in FEATURE_SETS.items():
        state = usable(data["state"], features + list(TARGETS) + ["rain"])
        wet = usable(data["rain"], features + ["rain"])
        # test rows that have every channel: the same days for both channel sets
        everything = FEATURE_SETS["seven_channels"]
        common = usable({"test": data["state"]["test"]}, everything)["test"]
        print(f"== {label}", flush=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Stochastic Optimizer")
            results, models, estimates = regression(state, features)
        for target, (name, model) in models.items():
            truth = common[target].to_numpy()
            results.append({"target": target, "model": name, "years": "test_same_days",
                            "subset": "all",
                            **scores(truth, model.predict(common[features].to_numpy()))})
        metrics += [{"channels": label, **row} for row in results]
        detection, rate = rain(wet, features)
        detections += [{"channels": label, **row} for row in detection]
        summary["channel_sets"][label] = {
            "samples": {"state": {n: len(t) for n, t in state.items()},
                        "rain": {n: len(t) for n, t in wet.items()}},
            "chosen": {t: m[0] for t, m in models.items()},
            "interval": interval(state, features), "rain_rate": rate,
        }
        if label == "seven_channels":
            name, model = models["water_vapour"]
            sample = subsample(state["validation"], 20000)
            importance = permutation_importance(
                model, sample[features].to_numpy(), sample["water_vapour"].to_numpy(),
                n_repeats=3, random_state=1, scoring="neg_root_mean_squared_error")
            pd.DataFrame({"feature": features, "rmse_increase": importance.importances_mean}
                         ).sort_values("rmse_increase", ascending=False).to_csv(
                OUT / "importance_water_vapour.csv", index=False, float_format="%.5g")
            figure, axes = plt.subplots(1, 3, figsize=(12, 4))
            for axis, (target, unit) in zip(axes, TARGETS.items()):
                truth = state["test"][target].to_numpy()
                top = float(np.percentile(truth, 99.5))
                axis.hist2d(truth, estimates[target], bins=80, range=[[0, top], [0, top]],
                            cmap="viridis", cmin=1)
                axis.plot([0, top], [0, top], color="black", linewidth=0.8)
                axis.set_title(f"{target.replace('_', ' ')} ({unit}), {models[target][0]}",
                               fontsize=9)
                axis.set_xlabel("ERA5")
                axis.set_ylabel("retrieval")
            figure.suptitle(f"Independent test year {YEARS['test']}, seven channels",
                            fontsize=10)
            figure.tight_layout()
            figure.savefig(OUT / "test_scatter.png", dpi=130)
            plt.close(figure)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(OUT / "metrics.csv", index=False, float_format="%.5g")
    pd.DataFrame(detections).to_csv(OUT / "rain_detection.csv", index=False,
                                    float_format="%.5g")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    chosen = metrics[(metrics.years == "test") & (metrics.subset == "all")]
    print(chosen[["channels", "target", "model", "n", "bias", "rmse", "correlation"]
                 ].to_string(index=False))
    print(pd.DataFrame(detections).to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
