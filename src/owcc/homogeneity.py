"""How much the water vapour trends depend on the steps found in the record.

A step in HOAPS minus a reference may belong to either record, so removing it is
not a correction but a sensitivity test: the trend is recomputed with the steps
against one reference removed, and with the record cut after the first large one.

Usage: python -m owcc.homogeneity  (after owcc.vapour)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from owcc import series, vapour
from owcc.download import ROOT

OUT = ROOT / "outputs" / "homogeneity"


def remove_steps(values: np.ndarray, time: pd.DatetimeIndex,
                 steps: list[tuple[str, float]]) -> np.ndarray:
    """Add every step to the months before it, so that the later level is kept."""
    result = np.array(values, dtype=float)
    for first_month_after, step in steps:
        result[time < pd.Timestamp(first_month_after + "-01")] += step
    return result


def variants(monthly: pd.DataFrame, breaks: pd.DataFrame, region: str) -> list[dict]:
    time = pd.DatetimeIndex(monthly.index)
    years = (time.year + (time.month - 0.5) / 12).to_numpy()
    hoaps = monthly[f"{region}__hoaps"].to_numpy()
    here = breaks[breaks["region"] == region]
    cases = [("as released", hoaps, np.ones(time.size, bool), "")]
    for reference in ("era5", "remss"):
        found = here[here["pair"] == f"hoaps-{reference}"]
        steps = [(r.first_month_after, float(r.step)) for r in found.itertuples()]
        if steps:
            cases.append((f"steps against {reference} removed",
                          remove_steps(hoaps, time, steps), np.ones(time.size, bool),
                          "; ".join(f"{m} {s:+.2f}" for m, s in steps)))
    early = here[(here["pair"] == "hoaps-era5") & (here["first_month_after"] < "1995")]
    if len(early):
        first = early["first_month_after"].iloc[0]
        cases.append((f"from {first}", hoaps, time >= pd.Timestamp(first + "-01"), ""))
    rows = []
    for name, values, use, steps in cases:
        row = {"region": region, "variant": name, "steps": steps,
               **{k: series.trend(values[use], years[use])[k]
                  for k in ("per_decade", "low", "high", "n")}}
        for reference in ("era5", "remss"):
            other = monthly[f"{region}__{reference}"].to_numpy()
            row[f"drift_against_{reference}"] = series.trend(
                (values - other)[use], years[use])["per_decade"]
            row[f"{reference}_same_months"] = series.trend(other[use], years[use])["per_decade"]
        rows.append(row)
    return rows


def main() -> int:
    monthly = pd.read_csv(ROOT / "outputs" / "vapour" / "monthly_anomalies.csv",
                          parse_dates=["month"], index_col="month")
    breaks = pd.read_csv(ROOT / "outputs" / "vapour" / "breaks.csv")
    rows = [row for region in vapour.REGIONS for row in variants(monthly, breaks, region)]
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "trend_variants.csv", index=False, float_format="%.4g")
    print(table.drop(columns="steps").to_string(index=False,
                                                float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
