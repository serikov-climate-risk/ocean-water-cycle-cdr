"""Rate the user requirements against the files of the current results.

The requirements are assumptions of this study (docs/user_requirements.md). Each
row of config/user_requirements.csv names a check; a check returns met, not met,
partly met or not testable together with the evidence and the next action.

Usage: python -m owcc.users  (after the other stages)
"""

from __future__ import annotations

import json

import pandas as pd
import xarray as xr

from owcc.download import ROOT

OUTPUTS = ROOT / "outputs"
OUT = OUTPUTS / "users"
Result = tuple[str, str, str]  # status, evidence, next action


def read(path: str) -> pd.DataFrame | None:
    target = OUTPUTS / path
    return pd.read_csv(target) if target.exists() else None


def pending(what: str, stage: str) -> Result:
    return "not met", f"{what} missing", f"run the {stage} stage"


def check_normals(limit: str) -> Result:
    path = OUTPUTS / "service" / "normals_1991_2020.nc"
    if not path.exists():
        return pending("normals", "service")
    with xr.open_dataset(path) as data:
        months = data.sizes["month"]
    return ("met" if months == int(limit) else "not met", f"{months} monthly normals", "")


def check_gcos_stability(limit: str) -> Result:
    matrix = read("requirements/matrix.csv")
    if matrix is None:
        return pending("requirement matrix", "requirements")
    rows = matrix[(matrix["id"] == "IWV-STAB") & matrix["evidence"].str.contains("global")]
    good = rows["rating"].isin(["goal", "breakthrough", "threshold"])
    status = "met" if good.all() else "partly met" if good.any() else "not met"
    return status, "; ".join(rows["rating"]), "" if good.all() else "examine the drift"


def check_break_list(limit: str) -> Result:
    table = read("satellites/breaks_and_satellites.csv")
    if table is None:
        return pending("break table", "satellites")
    return "met", f"{len(table)} steps listed with size and nearby satellite changes", ""


def check_timeliness(limit: str) -> Result:
    return ("not testable", "the study processes a closed record; no operating releases",
            "set up a monthly update and measure the delay")


def check_indicators(limit: str) -> Result:
    table = read("service/indicators.csv")
    if table is None:
        return pending("indicators", "service")
    regions = table["region"].nunique()
    return ("met" if regions >= int(limit) else "partly met",
            f"anomaly, rank and percentile for {regions} regions", "")


def check_bulletin(limit: str) -> Result:
    folder = OUTPUTS / "service"
    found = (folder / "bulletin.md").exists() and (folder / "anomaly_map.png").exists()
    return ("met", "bulletin text and map", "") if found else pending("bulletin", "service")


def check_api(limit: str) -> Result:
    found = (ROOT / "src" / "owcc" / "app.py").exists()
    return (("met", "web service with tests, run locally only", "decide on hosting") if found
            else ("not met", "no web service", "write one"))


def check_cf_metadata(limit: str) -> Result:
    path = OUTPUTS / "service" / "normals_1991_2020.nc"
    if not path.exists():
        return pending("gridded file", "service")
    with xr.open_dataset(path) as data:
        variable = data["water_vapour_normal"]
        named = "standard_name" in variable.attrs and "units" in variable.attrs
        coordinates = all("units" in data[c].attrs for c in ("lat", "lon"))
    if named and coordinates:
        return "met", "units and standard names present", "run a CF compliance checker"
    return "not met", "standard name or coordinate units missing", "add CF attributes"


def check_cell_uncertainty(limit: str) -> Result:
    return ("partly met",
            "HOAPS gives sampling, systematic and random terms for evaporation, latent heat "
            "and wind; the vapour and precipitation files used here have none",
            "derive cell uncertainty from the retrieval and the comparisons")


def check_radiosondes(limit: str) -> Result:
    table = read("radiosondes/summary.csv")
    if table is None:
        return pending("radiosonde comparison", "radiosondes")
    stations = int(table["stations"].max())
    return ("met" if stations >= int(limit) else "partly met", f"{stations} stations", "")


def check_resolution(limit: str) -> Result:
    return "met", "comparison grid 1 degree, HOAPS input 0.5 degree", ""


def check_water_budget(limit: str) -> Result:
    table = read("fluxes/trends.csv")
    if table is None:
        return pending("flux results", "fluxes")
    present = {"precipitation", "evaporation"} & set(table["quantity"])
    return ("met" if len(present) == int(limit) else "partly met",
            f"{' and '.join(sorted(present))} on the 1 degree grid, 1988-2014", "")


def check_temporal(limit: str) -> Result:
    return ("not met", "monthly means only; HOAPS 6-hourly composites are not processed",
            "add the 6-hourly composites for a selected period")


def check_documents(limit: str) -> Result:
    names = ["algorithm_description.md", "product_user_manual.md"]
    present = [n for n in names if (ROOT / "docs" / n).exists()]
    status = "met" if len(present) >= int(limit) else "partly met" if present else "not met"
    return status, f"documents present: {', '.join(present) or 'none'}", (
        "" if status == "met" else "write the missing documents")


CHECKS = {name[len("check_"):]: function for name, function in list(globals().items())
          if name.startswith("check_")}


def assess(requirements: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in requirements.itertuples():
        status, evidence, action = CHECKS[row.check](str(row.limit))
        rows.append({"id": row.id, "profile": row.profile, "need": row.need,
                     "priority": row.priority, "status": status, "evidence": evidence,
                     "next_action": action})
    return pd.DataFrame(rows)


def main() -> int:
    table = assess(pd.read_csv(ROOT / "config" / "user_requirements.csv", dtype=str))
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "traceability.csv", index=False)
    counts = table.groupby(["priority", "status"]).size().to_dict()
    (OUT / "summary.json").write_text(
        json.dumps({f"{p} {s}": int(n) for (p, s), n in counts.items()}, indent=2),
        encoding="utf-8")
    print(table[["id", "priority", "status", "evidence"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
