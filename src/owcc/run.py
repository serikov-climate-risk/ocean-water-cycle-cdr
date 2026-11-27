"""Rebuild every result whose inputs or code have changed.

A stage waits while one of its required files is not on disk, and runs again when
an optional file arrives. After an interruption the same command continues with
the stages that are not finished.

Usage: python -m owcc.run [--force] [stage ...]
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import traceback
from dataclasses import dataclass

from owcc.download import ROOT, load_manifest, write_json

STATE = ROOT / "outputs" / "state.json"
HOAPS_VAPOUR = ("hoaps_tcwv_tcdr_1988_2014.zip", "hoaps_tcwv_icdr_2015_2020.zip")
HOAPS_FLUXES = tuple(f"cmsaf/ORD731{n}.tar" for n in (17, 18, 19, 20))
ERA5_VAPOUR = "era5_tcwv_wind_sst_1988_2020.nc"
ERA5_FLUXES = "era5_precip_evap_lhf_1988_2020.nc"


@dataclass(frozen=True)
class Stage:
    name: str
    modules: tuple[str, ...]  # source files whose change makes the result stale
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    any_of: str = ""  # needs at least one downloaded file whose name starts like this
    follows: tuple[str, ...] = ()  # stages used when they have run, not waited for
    at_least: int = 1  # how many of the `any_of` files are needed


STAGES = (
    Stage("vapour", ("vapour", "compare", "series", "grid"),
          required=HOAPS_VAPOUR + (ERA5_VAPOUR, "remss_merged_vapour_1988_2025.nc")),
    Stage("satellites", ("satellites",), after=("vapour",)),
    Stage("fluxes", ("fluxes", "compare", "series", "grid"),
          required=HOAPS_FLUXES + (ERA5_VAPOUR, "gpcp_precip_monthly.nc"),
          optional=(ERA5_FLUXES,)),
    Stage("quality", ("quality",), required=HOAPS_VAPOUR + HOAPS_FLUXES[:1]),
    Stage("radiosondes", ("radiosondes", "series", "grid"), after=("vapour",), any_of="igra/"),
    Stage("forward", ("forward",)),
    Stage("retrieval", ("retrieval", "grid"), after=("vapour",), any_of="arco/", at_least=18),
    Stage("clouds", ("clouds", "series", "grid", "compare"), after=("vapour", "fluxes"),
          any_of="clara", at_least=4, optional=("isccp_hgm_cloud_amount_1988_2016.nc",)),
    Stage("homogeneity", ("homogeneity",), after=("vapour",)),
    Stage("drift", ("drift",), required=("igra2-metadata.txt",), after=("radiosondes",)),
    Stage("onedvar", ("onedvar", "forward"), required=("era5_tcwv_wind_sst_1988_2020.nc",),
          after=("radiosondes", "retrieval")),
    Stage("verification", ("verification",), after=("onedvar",)),
    Stage("extremes", ("extremes",), required=HOAPS_FLUXES[:1] + (ERA5_FLUXES,
          "gpcp_precip_monthly.nc"), after=("fluxes",)),
    Stage("requirements", ("requirements",), after=("vapour", "fluxes")),
    Stage("service", ("service",), after=("vapour",), optional=("nao_monthly.txt",)),
    Stage("sections", ("sections", "grid"), after=("vapour",)),
    Stage("diagnostics", ("diagnostics", "series", "grid"), after=("vapour",)),
    Stage("release", ("release",), after=("vapour", "satellites", "fluxes", "quality",
                                          "requirements", "diagnostics"),
          follows=("radiosondes", "retrieval", "forward", "clouds", "homogeneity", "drift",
                   "onedvar", "verification", "extremes")),
    Stage("users", ("users", "app"), after=("requirements", "service", "satellites", "fluxes"),
          follows=("radiosondes",)),
    Stage("briefing", ("briefing",), after=("release",),
          follows=("radiosondes", "retrieval", "forward", "clouds", "service", "homogeneity",
                   "drift", "onedvar", "extremes")),
)


def stage_key(stage: Stage, manifest: dict, keys: dict) -> str:
    digest = hashlib.sha256()
    for module in stage.modules:
        digest.update((ROOT / "src" / "owcc" / f"{module}.py").read_bytes())
    for name in stage.required + stage.optional:
        digest.update(manifest.get(name, {}).get("sha256", "absent").encode())
    if stage.any_of:
        for name in sorted(n for n in manifest if n.startswith(stage.any_of)):
            digest.update(manifest[name]["sha256"].encode())
    for name in stage.after:
        digest.update(keys[name].encode())
    for name in stage.follows:
        digest.update(keys.get(name, "absent").encode())
    for path in sorted((ROOT / "config").glob("*.csv")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run(selected: list[str], force: bool) -> int:
    manifest = load_manifest()
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    keys: dict[str, str] = {}
    failed = 0
    for stage in STAGES:
        missing = [n for n in stage.required if n not in manifest]
        if stage.any_of:
            present = sum(n.startswith(stage.any_of) for n in manifest)
            if present < stage.at_least:
                missing.append(f"files {stage.any_of}* ({present} of {stage.at_least})")
        blocked = [n for n in stage.after if n not in keys]
        if missing or blocked:
            print(f"{stage.name}: waiting for {', '.join(missing + blocked)}", flush=True)
            continue
        key = stage_key(stage, manifest, keys)
        wanted = not selected or stage.name in selected
        if state.get(stage.name) == key and not (force and wanted):
            print(f"{stage.name}: up to date", flush=True)
            keys[stage.name] = key
            continue
        if not wanted:
            print(f"{stage.name}: out of date, not selected", flush=True)
            continue
        print(f"{stage.name}: running", flush=True)
        try:
            importlib.import_module(f"owcc.{stage.name}").main()
        except Exception:
            traceback.print_exc()
            failed += 1
            continue
        keys[stage.name] = key
        state[stage.name] = key
        STATE.parent.mkdir(parents=True, exist_ok=True)
        write_json(STATE, state)
        print(f"{stage.name}: done", flush=True)
    return 1 if failed else 0


def main(argv: list[str]) -> int:
    return run([a for a in argv if not a.startswith("--")], "--force" in argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
