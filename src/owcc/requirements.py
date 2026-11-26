"""Rate the monthly HOAPS products against the GCOS-245 requirements.

Ratings: goal, breakthrough or threshold (best level reached), not met,
inconclusive (the interval spans levels without an answer) and not testable.

How each item is judged is part of the result and is written next to it:

* resolution: grid spacing and averaging period of the product,
* uncertainty: twice the root mean square difference from a reference per grid
  cell, median over 30 to 60 degrees latitude (GCOS values refer to mid
  latitudes). The difference includes the error of the reference, so a value
  within a limit supports it and a larger value does not disprove it,
* stability: the 95 % interval of the drift of HOAPS minus reference.

Precipitation limits are given by GCOS in mm. This study reads them as mm per
month, the accumulation period of the product.

Usage: python -m owcc.requirements  (after owcc.vapour and owcc.fluxes)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from owcc import fluxes, grid, vapour
from owcc.download import ROOT

OUT = ROOT / "outputs" / "requirements"
LEVELS = ("goal", "breakthrough", "threshold")
GRID_SPACING_KM = 0.5 * 111.2  # HOAPS 0.5 degree cells, north to south
PERIOD_HOURS = 720.0  # monthly means
DAYS_PER_MONTH = 30.44


def rate_upper_limit(value: float, row: pd.Series) -> str:
    """Level reached by a quantity that has to stay at or below each limit."""
    for level in LEVELS:
        if value <= row[level]:
            return level
    return "not met"


def rate_drift(low: float, high: float, row: pd.Series) -> str:
    """Level reached by a drift known as an interval."""
    largest = max(abs(low), abs(high))
    smallest = 0.0 if low <= 0.0 <= high else min(abs(low), abs(high))
    for level in LEVELS:
        if largest <= row[level]:
            return level
    return "not met" if smallest > row["threshold"] else "inconclusive"


def cell_difference(first: np.ndarray, second: np.ndarray, lat: np.ndarray) -> float:
    """Median over mid-latitude cells of the root mean square difference in time."""
    both = np.isfinite(first) & np.isfinite(second)
    count = both.sum(axis=0)
    square = np.where(both, (first - second) ** 2, 0.0).sum(axis=0)
    usable = count >= 0.8 * first.shape[0]
    band = (np.abs(lat) >= 30) & (np.abs(lat) <= 60)
    cells = usable & band[:, None]
    return float(np.median(np.sqrt(square[cells] / count[cells])))


def pairs():
    """Product, reference name, HOAPS field, reference field and latitudes."""
    cube = vapour.build_cube()
    for reference in ("era5", "remss"):
        yield "vapour", reference, cube["hoaps"].values, cube[reference].values, grid.LAT
    for product, quantity in (("wind", "wind"), ("latent_heat", "latent_heat"),
                              ("precipitation", "precipitation")):
        reference = fluxes.era5_cube(quantity)
        if reference is not None:
            yield product, "era5", fluxes.hoaps_cube(quantity), reference, grid.LAT
    records, lat, _ = fluxes.gpcp_pair()
    yield "precipitation", "gpcp", records["hoaps"], records["gpcp"], lat


def drift_table() -> pd.DataFrame:
    first = pd.read_csv(ROOT / "outputs" / "vapour" / "differences.csv").assign(product="vapour")
    second = pd.read_csv(ROOT / "outputs" / "fluxes" / "differences.csv")
    second = second.rename(columns={"quantity": "product"})
    return pd.concat([first, second], ignore_index=True)


def assess() -> pd.DataFrame:
    limits = pd.read_csv(ROOT / "config" / "gcos_requirements.csv")
    uncertainty = {}
    for product, reference, hoaps, other, lat in pairs():
        factor = DAYS_PER_MONTH if product == "precipitation" else 1.0
        uncertainty.setdefault(product, []).append(
            (reference, 2 * factor * cell_difference(hoaps, other, lat)))
    drifts = drift_table()
    rows = []

    def add(row, rating, evidence, value=np.nan):
        rows.append({"id": row["id"], "product": row["product"], "quantity": row["quantity"],
                     "unit": row["unit"], **{level: row[level] for level in LEVELS},
                     "value": value, "rating": rating, "evidence": evidence})

    for _, row in limits.iterrows():
        product = row["product"]
        if row["quantity"] == "horizontal_resolution":
            add(row, rate_upper_limit(GRID_SPACING_KM, row), "0.5 degree grid",
                GRID_SPACING_KM)
        elif row["quantity"] == "temporal_resolution":
            add(row, rate_upper_limit(PERIOD_HOURS, row),
                "monthly means (6-hourly composites exist and are not assessed)", PERIOD_HOURS)
        elif row["quantity"] == "timeliness":
            add(row, "not testable", "delivery delay of releases is not part of the data")
        elif row["quantity"] == "uncertainty_2sigma":
            if product not in uncertainty:
                add(row, "not testable", "no reference on disk yet")
            for reference, value in uncertainty.get(product, []):
                level = rate_upper_limit(value, row)
                add(row, level if level != "not met" else "inconclusive",
                    f"2 x cell RMS difference from {reference}, 30-60 degrees", value)
        else:
            factor = DAYS_PER_MONTH if product == "precipitation" else 1.0
            found = drifts[drifts["product"] == product]
            if found.empty:
                add(row, "not testable", "no reference on disk yet")
            for _, drift in found.iterrows():
                add(row, rate_drift(factor * drift["drift_low"], factor * drift["drift_high"], row),
                    f"drift of {drift['pair']}, {drift['region']}: "
                    f"{factor * drift['drift_low']:.3g} to {factor * drift['drift_high']:.3g}",
                    factor * drift["drift_per_decade"])
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    table = assess()
    table.to_csv(OUT / "matrix.csv", index=False, float_format="%.4g")
    print(table[["id", "value", "rating", "evidence"]].to_string(
        index=False, float_format=lambda v: f"{v:.3g}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
