"""Release gate and validation report built from the result tables.

Every check ends in pass, warning, fail or not run. The record is released when
nothing fails and everything has run, released with documented limitations when
there are warnings only, and held otherwise. The report states numbers taken
from the tables of the same run.

Usage: python -m owcc.release  (after the other stages)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xarray as xr

from owcc import __version__, vapour
from owcc.download import ROOT, load_manifest

OUTPUTS = ROOT / "outputs"
OUT = OUTPUTS / "release"
PHYSICAL_RANGE = (0.0, 80.0)  # kg m-2, monthly means over the ocean


def check(name: str, status: str, detail: str) -> dict:
    return {"check": name, "status": status, "detail": detail}


def decide(checks: list[dict]) -> str:
    states = {c["status"] for c in checks}
    if "fail" in states or "not run" in states:
        return "hold"
    return "release with documented limitations" if "warning" in states else "release"


def table(path: str) -> pd.DataFrame | None:
    target = OUTPUTS / path
    return pd.read_csv(target) if target.exists() else None


def run_checks() -> list[dict]:
    checks = []
    manifest = load_manifest()
    missing = [n for n in vapour.INPUTS if "sha256" not in manifest.get(n, {})]
    checks.append(check("inputs traceable", "fail" if missing else "pass",
                        f"missing checksums: {missing}" if missing
                        else "every input has a checksum in the manifest"))
    with xr.open_dataset(vapour.CUBE) as cube:
        values = cube["hoaps"].values
        months = cube.sizes["time"]
    empty = int((~np.isfinite(values).any(axis=(1, 2))).sum())
    checks.append(check("completeness", "fail" if empty or months != 396 else "pass",
                        f"{months} months, {empty} without data"))
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    inside = PHYSICAL_RANGE[0] <= low and high <= PHYSICAL_RANGE[1]
    checks.append(check("physical range", "pass" if inside else "fail",
                        f"{low:.1f} to {high:.1f} kg m-2"))
    matrix = table("requirements/matrix.csv")
    if matrix is None:
        checks.append(check("stability against GCOS", "not run", "no requirement matrix"))
    else:
        rows = matrix[(matrix["id"] == "IWV-STAB") & matrix["evidence"].str.contains("global")]
        ratings = set(rows["rating"])
        status = ("fail" if "not met" in ratings else
                  "warning" if "inconclusive" in ratings else "pass")
        checks.append(check("stability against GCOS", status,
                            "; ".join(f"{r.rating}: {r.evidence}" for r in rows.itertuples())))
    breaks = table("satellites/breaks_and_satellites.csv")
    if breaks is None:
        checks.append(check("homogeneity", "not run", "no break table"))
    else:
        found = breaks[breaks["region"] == "global_70"]
        checks.append(check(
            "homogeneity", "warning" if len(found) else "pass",
            "; ".join(f"{r.pair} {r.first_month_after} step {r.step:+.2f}"
                      for r in found.itertuples()) or "no significant step"))
    sondes = table("radiosondes/summary.csv")
    if sondes is None:
        checks.append(check("radiosonde comparison", "not run", "station files not processed"))
    else:
        row = sondes[sondes["record"] == "hoaps"].iloc[0]
        checks.append(check(
            "radiosonde comparison", "pass" if row["correlation"] >= 0.7 else "warning",
            f"HOAPS median anomaly correlation {row['correlation']:.2f} "
            f"at {int(row['stations'])} stations"))
    return checks


def markdown(frame: pd.DataFrame, columns: list[str], digits: int = 3) -> list[str]:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in frame[columns].itertuples(index=False):
        cells = [f"{v:.{digits}g}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join("" if c == "nan" else c for c in cells) + " |")
    return lines + [""]


def report(checks: list[dict]) -> str:
    lines = [f"# Validation report, version {__version__}", "",
             "Water vapour, precipitation, fluxes and wind over the ocean from HOAPS 4.0, "
             "compared with reanalysis, other satellite records and radiosondes. Research "
             "study on open data, not a product of CM SAF or DWD.", "",
             f"**Release decision: {decide(checks)}**", "", "## Release checks", ""]
    lines += markdown(pd.DataFrame(checks), ["check", "status", "detail"])

    def section(title: str, path: str, columns: list[str], select=None, note: str = ""):
        frame = table(path)
        lines.extend([f"## {title}", ""])
        if note:
            lines.extend([note, ""])
        if frame is None:
            lines.extend(["Not run: the inputs are not complete.", ""])
            return
        lines.extend(markdown(frame if select is None else frame[select(frame)], columns))

    section("Water vapour trends per decade", "vapour/trends.csv",
            ["region", "record", "per_decade", "low", "high"],
            lambda f: f["period"] == "1988-2020",
            "kg m-2 per decade, 1988-2020, 95 % interval allowing for autocorrelation.")
    section("Water vapour differences", "vapour/differences.csv",
            ["region", "pair", "bias", "rmsd", "correlation", "drift_per_decade",
             "drift_low", "drift_high"])
    section("Steps and satellite changes", "satellites/breaks_and_satellites.csv",
            ["region", "pair", "first_month_after", "step", "satellite_changes_nearby"],
            note="A change of satellites close to a step suggests a cause and does not prove it.")
    section("Precipitation, fluxes and wind: trends", "fluxes/trends.csv",
            ["quantity", "comparison", "region", "record", "per_decade", "low", "high"])
    section("Quality control with inserted errors", "quality/detection.csv",
            ["quantity", "pattern", "size", "detector", "share_found"],
            note="Share of inserted errors found when each detector flags 1 % of the cells.")
    section("Radiosondes (surface to 500 hPa)", "radiosondes/summary.csv",
            ["record", "stations", "mean_difference", "anomaly_rmsd", "correlation",
             "drift_per_decade"])
    section("GCOS-245 requirements", "requirements/matrix.csv",
            ["id", "value", "rating", "evidence"])
    section("Trend intervals: model against block bootstrap", "diagnostics/trend_intervals.csv",
            ["region", "record", "per_decade", "model_low", "model_high", "block24_low",
             "block24_high"])
    section("Retrieval from brightness temperatures: test year against ERA5",
            "retrieval/metrics.csv",
            ["channels", "years", "target", "model", "n", "bias", "rmse", "correlation"],
            lambda f: f["years"].isin(["test", "test_same_days"]) & (f["subset"] == "all"),
            "The two channel sets cover different days: without 91 GHz also the days on "
            "which those channels are missing.")
    section("Rain detection against ERA5", "retrieval/rain_detection.csv",
            ["channels", "model", "years", "probability_of_detection", "false_alarm_ratio",
             "critical_success_index"])
    section("Sensitivity of the channels to water vapour", "forward/sensitivity.csv",
            ["atmosphere", "channel", "kelvin_per_kg_m2"])
    section("Cloud fraction", "clouds/summary.csv",
            ["region", "mean_percent", "trend_per_decade", "low", "high",
             "correlation_with_water_vapour"])
    section("Water vapour trends with the steps removed (sensitivity, not a correction)",
            "homogeneity/trend_variants.csv",
            ["region", "variant", "per_decade", "low", "high", "drift_against_era5",
             "drift_against_remss"])
    section("Drift against radiosondes by station network", "drift/networks.csv",
            ["network", "stations", "median_drift_hoaps", "median_drift_era5",
             "median_drift_remss"],
            note="kg m-2 per decade. A drift shared by all three records points to the station "
                 "series or to point against area, not to one record.")
    section("Simulated against measured brightness temperatures at island stations",
            "onedvar/departures.csv",
            ["sample", "channel", "n", "mean_before", "std_before", "mean_after", "std_after"],
            note="K, measured minus simulated, before and after the correction fitted on 2008.")
    section("Water vapour at island stations: simplified 1D-Var and other estimates",
            "onedvar/metrics.csv",
            ["subset", "year", "method", "n", "bias", "rmse", "correlation"],
            lambda f: f["subset"] == "all", "kg m-2 against the full radiosonde column.")
    section("1D-Var against the other estimates: difference in root mean square error",
            "onedvar/differences.csv", ["other", "rmse_difference", "low", "high", "stations"],
            note="kg m-2, 1D-Var minus the other estimate; 95 % interval from drawing whole "
                 "stations.")
    section("Uncertainty stated by the 1D-Var", "onedvar/coverage.csv",
            ["standard_deviations", "expected", "found", "n"],
            note="Share of the errors of accepted retrievals within the stated uncertainty.")
    section("Cloud fraction: CLARA-A3 minus ISCCP", "clouds/reference_differences.csv",
            ["region", "bias", "rmsd", "correlation", "drift_per_decade", "drift_low",
             "drift_high"])
    section("Largest monthly precipitation values", "extremes/largest_precipitation.csv",
            ["month", "lat", "lon", "value", "era5", "gpcp", "label"],
            note="mm per day. The labels are screening rules, not proof.")
    lines += ["## Limits", "",
              "- ERA5 assimilates satellite and radiosonde data; the RSS record uses the same "
              "instruments as HOAPS. No comparison here is fully independent.",
              "- Satellite records cover the ice-free ocean; results do not hold over land.",
              "- The 1D-Var is a simplified one: five channels, one sensor, a flat sea with a "
              "fitted wind term, no scattering. It is not the HOAPS retrieval.",
              "- Sector limits in longitude are choices of this study.",
              "- Precipitation limits of GCOS are read as mm per month.", ""]
    return "\n".join(lines)


def main() -> int:
    checks = run_checks()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(checks).to_csv(OUT / "checklist.csv", index=False)
    (OUT / "validation_report.md").write_text(report(checks), encoding="utf-8")
    decision = {"version": __version__, "decision": decide(checks)}
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(pd.DataFrame(checks).to_string(index=False))
    print(decision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
