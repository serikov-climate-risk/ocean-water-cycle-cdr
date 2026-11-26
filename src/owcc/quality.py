"""Quality control of the HOAPS monthly fields, tested with inserted errors.

Three detectors give every ocean cell a suspicion score:

* climatology: distance from the median of the same cell and calendar month in
  all years, in robust standard deviations,
* neighbours: distance from the median of the surrounding cells,
* forest: an isolation forest on both distances, the number of observations and
  the scatter inside the month.

Errors of known size are inserted into test months, either in single cells or in
blocks of 7 x 7 cells with a common sign. Each detector flags the same share of
cells, so the share of inserted errors it finds can be compared. The
real fields contain unknown errors too, so flagged cells that were not inserted
are not proven false alarms.

Usage: python -m owcc.quality
"""

from __future__ import annotations

import warnings

import netCDF4
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from owcc.download import ROOT
from owcc.ingest import INTERIM

OUT = ROOT / "outputs" / "quality"
YEARS = range(1988, 2015)
TEST_MONTHS = (1, 7)
TEST_YEARS = (1990, 1998, 2006, 2012)
FLAG_SHARE = 0.01
INSERT_SHARE = 0.005
SIZES = (3.0, 5.0, 8.0)  # inserted error in robust standard deviations
BLOCK = 7  # edge length of a block error in cells
VARIABLES = {"precipitation": "rain", "water_vapour": "wvpa"}


def read(quantity: str, year: int, month: int) -> dict[str, np.ndarray]:
    variable = VARIABLES[quantity]
    if quantity == "precipitation":
        path = INTERIM / "PRE" / f"PREmm{year}{month:02d}01000000213SCPOS01GL.nc"
        index = 0
    else:
        path = INTERIM / f"hoaps-g.r30.m01.wvpa.{year}.nc"
        index = month - 1
    with netCDF4.Dataset(path) as data:
        fields = {
            key: np.ma.filled(data[name][index].astype(np.float32), np.nan)
            for key, name in (("value", variable), ("count", "numo"), ("scatter", "stdv"))
        }
        fields["lat"], fields["lon"] = np.asarray(data["lat"][:]), np.asarray(data["lon"][:])
    return fields


def climatology(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and robust standard deviation over years, with a floor for quiet cells."""
    with np.errstate(all="ignore"):
        median = np.nanmedian(stack, axis=0)
        deviation = 1.4826 * np.nanmedian(np.abs(stack - median), axis=0)
    floor = np.nanpercentile(deviation, 20)
    return median, np.maximum(deviation, floor)


def neighbour_median(field: np.ndarray) -> np.ndarray:
    """Median of the eight surrounding cells; longitude wraps around."""
    padded = np.pad(field, ((1, 1), (0, 0)), constant_values=np.nan)
    shifted = [np.roll(padded, (dy, dx), axis=(0, 1))[1:-1]
               for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    with np.errstate(all="ignore"):
        return np.nanmedian(np.stack(shifted), axis=0)


def features(fields: dict, median: np.ndarray, spread: np.ndarray) -> np.ndarray:
    value = fields["value"]
    return np.stack([
        (value - median) / spread,
        (value - neighbour_median(value)) / spread,
        np.log1p(fields["count"]),
        fields["scatter"] / spread,
    ], axis=-1)


def insert_errors(value: np.ndarray, spread: np.ndarray, size: float,
                  rng: np.random.Generator, block: int = 1) -> tuple[np.ndarray, np.ndarray]:
    usable = np.isfinite(value) & np.isfinite(spread)
    ocean = np.flatnonzero(usable)
    wanted = int(INSERT_SHARE * ocean.size)
    changed = value.copy().ravel()
    if block == 1:
        chosen = rng.choice(ocean, wanted, replace=False)
        sign = rng.choice([-1.0, 1.0], chosen.size)
    else:
        taken = np.zeros(value.shape, dtype=bool)
        signs = np.zeros(value.shape)
        for centre in rng.permutation(ocean):
            row, column = np.unravel_index(centre, value.shape)
            area = (slice(max(row - block // 2, 0), row + block // 2 + 1),
                    slice(max(column - block // 2, 0), column + block // 2 + 1))
            if taken[area].any() or usable[area].mean() < 1.0:
                continue
            taken[area] = True
            signs[area] = rng.choice([-1.0, 1.0])
            if taken.sum() >= wanted:
                break
        chosen = np.flatnonzero(taken)
        sign = signs.ravel()[chosen]
    shifted = changed[chosen] + sign * size * spread.ravel()[chosen]
    # a quantity that cannot be negative turns a downward error into an upward one
    shifted = np.where(shifted < 0, changed[chosen] + size * spread.ravel()[chosen], shifted)
    changed[chosen] = shifted
    truth = np.zeros(value.size, dtype=bool)
    truth[chosen] = True
    return changed.reshape(value.shape), truth.reshape(value.shape)


def flag(score: np.ndarray, share: float = FLAG_SHARE) -> np.ndarray:
    valid = np.isfinite(score)
    return valid & (score >= np.quantile(score[valid], 1 - share))


def evaluate(quantity: str, seed: int = 3) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    results, extremes = [], []
    for month in TEST_MONTHS:
        years = {year: read(quantity, year, month) for year in YEARS}
        stack = np.stack([years[y]["value"] for y in YEARS])
        median, spread = climatology(stack)
        training = np.concatenate([
            features(years[y], median, spread)[np.isfinite(years[y]["value"])][::40]
            for y in YEARS if y not in TEST_YEARS])
        training = training[np.isfinite(training).all(axis=1)]
        forest = IsolationForest(n_estimators=100, max_samples=4096, random_state=seed,
                                 n_jobs=1).fit(training)
        for year in YEARS:  # the largest values of the record, with their support
            value = years[year]["value"]
            row, column = np.unravel_index(np.nanargmax(value), value.shape)
            extremes.append({
                "quantity": quantity, "year": year, "month": month,
                "maximum": float(value[row, column]),
                "lat": float(years[year]["lat"][row]), "lon": float(years[year]["lon"][column]),
                "observations": float(years[year]["count"][row, column]),
                "median_observations": float(np.median(
                    years[year]["count"][np.isfinite(value)])),
                "climatology": float(median[row, column]),
            })
        for year in TEST_YEARS:
            for size, block in ((s, b) for s in SIZES for b in (1, BLOCK)):
                value, truth = insert_errors(years[year]["value"], spread, size, rng, block)
                fields = {**years[year], "value": value}
                table = features(fields, median, spread)
                valid = np.isfinite(table).all(axis=-1)
                forest_score = np.full(value.shape, np.nan)
                forest_score[valid] = -forest.score_samples(table[valid])
                scores = {
                    "climatology": np.abs(table[..., 0]),
                    "neighbours": np.abs(table[..., 1]),
                    "forest": forest_score,
                }
                scores["climatology_and_neighbours"] = np.minimum(scores["climatology"],
                                                                  scores["neighbours"])
                for name, score in scores.items():
                    flagged = flag(score)
                    results.append({
                        "quantity": quantity, "month": month, "year": year, "size": size,
                        "pattern": "single" if block == 1 else "block",
                        "detector": name, "inserted": int(truth.sum()),
                        "found": int((flagged & truth).sum()), "flagged": int(flagged.sum()),
                    })
        print(f"{quantity}: month {month} done", flush=True)
    return results, extremes


def main() -> int:
    # cells that are never ocean give all-missing slices, which stay missing
    warnings.filterwarnings("ignore", "All-NaN slice encountered")
    OUT.mkdir(parents=True, exist_ok=True)
    results, extremes = [], []
    for quantity in VARIABLES:
        found, largest = evaluate(quantity)
        results += found
        extremes += largest
    detail = pd.DataFrame(results)
    detail.to_csv(OUT / "detection_detail.csv", index=False)
    summary = detail.groupby(["quantity", "pattern", "size", "detector"])[
        ["inserted", "found"]].sum()
    summary["share_found"] = summary["found"] / summary["inserted"]
    summary.to_csv(OUT / "detection.csv", float_format="%.4f")
    largest = pd.DataFrame(extremes).sort_values(["quantity", "maximum"], ascending=[True, False])
    largest.to_csv(OUT / "extremes.csv", index=False, float_format="%.5g")
    print(summary.to_string())
    print(largest.groupby("quantity").head(6).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
