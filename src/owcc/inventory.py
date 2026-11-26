"""Check completeness, grid and value ranges of the unpacked CM SAF files.

Usage: python -m owcc.inventory
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xarray as xr

from owcc.download import ROOT
from owcc.ingest import INTERIM

VARIABLES = {"PRE": "rain", "EVA": "evap", "LHF": "late", "SWS": "wind"}
EXPECTED = pd.date_range("1987-07-01", "2014-12-01", freq="MS")


def inspect(code: str, variable: str) -> dict:
    months, grids = [], set()
    low, high, missing, empty = np.inf, -np.inf, [], []
    for path in sorted((INTERIM / code).glob("*.nc")):
        with xr.open_dataset(path) as data:
            values = data[variable].values
            month = pd.Timestamp(data["time"].values[0]).normalize().replace(day=1)
            grids.add((data["lat"].values.tobytes(), data["lon"].values.tobytes()))
        months.append(month)
        share = float(np.isnan(values).mean())
        missing.append(share)
        if share == 1.0:
            empty.append(month.strftime("%Y-%m"))
            continue
        low = min(low, float(np.nanmin(values)))
        high = max(high, float(np.nanmax(values)))
    found = pd.DatetimeIndex(months)
    return {
        "files": len(months),
        "absent_months": [m.strftime("%Y-%m") for m in EXPECTED.difference(found)],
        "duplicate_months": int(found.duplicated().sum()),
        "empty_months": empty,
        "grids": len(grids),
        "minimum": round(low, 3),
        "maximum": round(high, 3),
        "nan_share_min": round(min(missing), 3),
        "nan_share_median": round(float(np.median(missing)), 3),
        "nan_share_max": round(max(missing), 3),
    }


def main() -> int:
    report = {code: inspect(code, variable) for code, variable in VARIABLES.items()}
    (ROOT / "data" / "inventory_cmsaf.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
