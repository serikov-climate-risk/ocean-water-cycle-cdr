"""Which satellites entered the HOAPS record in each month, and how steps line up.

A step in a HOAPS minus reference series that falls next to a change of the
satellite set is a candidate for an instrument effect. It is not proof: the
references have inhomogeneities of their own.

Usage: python -m owcc.satellites  (after owcc.vapour)
"""

from __future__ import annotations

import netCDF4
import numpy as np
import pandas as pd

from owcc.download import ROOT

OUT = ROOT / "outputs" / "satellites"
BITS = {1: "F08", 2: "F10", 4: "F11", 8: "F13", 16: "F14", 32: "F15", 64: "F16",
        128: "F17", 256: "F18", 2048: "TMI", 4096: "GMI", 8192: "AMSR-E"}


def names(mask: int) -> list[str]:
    return [name for bit, name in BITS.items() if mask & bit]


def timeline() -> pd.DataFrame:
    """Union of the satellite bit masks of all cells, month by month, from the vapour files."""
    rows = []
    for year in range(1988, 2021):
        path = ROOT / "data" / "interim" / "hoaps" / f"hoaps-g.r30.m01.wvpa.{year}.nc"
        with netCDF4.Dataset(path) as data:
            for month in range(12):
                values = np.ma.filled(data["satm"][month].astype(np.float64), 0.0)
                present = np.unique(np.nan_to_num(values)).astype(np.int64)
                union = int(np.bitwise_or.reduce(present)) if present.size else 0
                rows.append({"month": pd.Timestamp(year, month + 1, 1), "mask": union,
                             "satellites": " ".join(names(union))})
    return pd.DataFrame(rows)


def changes(table: pd.DataFrame) -> pd.DataFrame:
    """Months in which the set of satellites differs from the month before."""
    rows = []
    for before, after in zip(table.itertuples(), table.iloc[1:].itertuples()):
        if before.mask != after.mask:
            rows.append({"month": after.month,
                         "added": " ".join(names(after.mask & ~before.mask)),
                         "removed": " ".join(names(before.mask & ~after.mask))})
    return pd.DataFrame(rows, columns=["month", "added", "removed"])


def months_between(first: pd.Timestamp, second: pd.Timestamp) -> int:
    return abs((first.year - second.year) * 12 + first.month - second.month)


def match(breaks: pd.DataFrame, changed: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """Add to every break the satellite changes within `window` months."""
    result = breaks.copy()
    found, chance = [], []
    for first in pd.to_datetime(breaks["first_month_after"] + "-01"):
        near = [f"{c.month:%Y-%m} +[{c.added}] -[{c.removed}]"
                for c in changed.itertuples() if months_between(first, c.month) <= window]
        found.append("; ".join(near))
    # share of all months that lie near some change: the rate expected by chance
    every = pd.date_range("1988-01-01", "2020-12-01", freq="MS")
    near_share = np.mean([any(months_between(m, c) <= window for c in changed["month"])
                          for m in every])
    chance = [near_share] * len(result)
    result["satellite_changes_nearby"] = found
    result["share_of_months_near_a_change"] = chance
    return result


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    table = timeline()
    changed = changes(table)
    table.to_csv(OUT / "timeline.csv", index=False)
    changed.to_csv(OUT / "changes.csv", index=False)
    breaks = pd.read_csv(ROOT / "outputs" / "vapour" / "breaks.csv")
    matched = match(breaks, changed)
    matched.to_csv(OUT / "breaks_and_satellites.csv", index=False, float_format="%.5g")
    print(changed.to_string(index=False))
    print(matched[["region", "pair", "first_month_after", "step", "satellite_changes_nearby",
                   "share_of_months_near_a_change"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
