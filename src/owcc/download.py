"""Download the input data and record size and SHA-256 of every file.

Files that exist and are listed in the manifest are skipped, so a rerun only
fetches what is missing. The ID of every CDS request is saved, so a rerun after
an interruption waits for the same job on the server instead of queueing a new
one. Network errors are retried. The CDS requests need a key in ~/.cdsapirc and the
accepted licences of both datasets.

Usage: python -m owcc.download [hoaps] [era5] [gpcp] [igra_list]
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.json"
JOBS = ROOT / "data" / "cds_jobs.json"

ATTEMPTS = 30
DEAD_STATES = ("failed", "rejected", "dismissed", "deleted")

MONTHS = [f"{m:02d}" for m in range(1, 13)]

HOAPS = "satellite-total-column-water-vapour-ocean"
ERA5 = "reanalysis-era5-single-levels-monthly-means"


def _hoaps_request(origin: str, record: str, first: int, last: int) -> dict:
    return {
        "origin": origin,
        "climate_data_record_type": record,
        "temporal_aggregation": "monthly",
        "year": [str(y) for y in range(first, last + 1)],
        "month": MONTHS,
        "variable": "all",
    }


def _era5_request(variables: list[str]) -> dict:
    return {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": variables,
        "year": [str(y) for y in range(1988, 2021)],
        "month": MONTHS,
        "time": ["00:00"],
        "grid": [0.5, 0.5],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


CDS_FILES = {
    "hoaps": [
        ("hoaps_tcwv_tcdr_1988_2014.zip", HOAPS, _hoaps_request("eumetsat", "tcdr", 1988, 2014)),
        ("hoaps_tcwv_icdr_2015_2020.zip", HOAPS, _hoaps_request("c3s", "icdr", 2015, 2020)),
    ],
    "era5": [
        ("era5_tcwv_wind_sst_1988_2020.nc", ERA5,
         _era5_request(["total_column_water_vapour", "10m_wind_speed", "sea_surface_temperature"])),
        ("era5_precip_evap_lhf_1988_2020.nc", ERA5,
         _era5_request(["total_precipitation", "evaporation", "surface_latent_heat_flux"])),
    ],
}

URL_FILES = {
    "gpcp": [("gpcp_precip_monthly.nc",
              "https://downloads.psl.noaa.gov/Datasets/gpcp/precip.mon.mean.nc")],
    "igra_list": [("igra2-station-list.txt",
                   "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-station-list.txt"),
                  ("igra2-metadata.txt",  # station history: changes of sondes and equipment
                   "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-metadata.txt")],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}


def write_json(path: Path, content) -> None:
    """Replace a JSON file in one step, so that a stopped process cannot damage it."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def record(name: str, path: Path, source: str, request: dict | None) -> None:
    manifest = load_manifest()
    manifest[name] = {
        "source": source,
        "request": request,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(MANIFEST, manifest)


def done(name: str) -> bool:
    path = RAW / name
    entry = load_manifest().get(name)
    return bool(entry) and path.exists() and path.stat().st_size == entry["bytes"]


def load_jobs() -> dict:
    return json.loads(JOBS.read_text(encoding="utf-8")) if JOBS.exists() else {}


def cds_job(client, name: str, dataset: str, request: dict):
    """Return the saved server job for this request, or submit a new one."""
    saved = load_jobs().get(name)
    if saved and saved["request"] == request:
        try:
            remote = client.get_remote(saved["id"])
            if remote.status not in DEAD_STATES:
                return remote
        except Exception as error:
            if getattr(getattr(error, "response", None), "status_code", None) != 404:
                raise
    remote = client.submit(dataset, request)
    jobs = load_jobs()
    jobs[name] = {"id": remote.request_id, "request": request}
    write_json(JOBS, jobs)
    return remote


def fetch_cds(name: str, dataset: str, request: dict) -> str | None:
    """Download one CDS file; return None on success, else the last error."""
    import cdsapi

    part = RAW / (name + ".part")
    last = ""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            client = cdsapi.Client(wait_until_complete=False).client
            remote = cds_job(client, name, dataset, request)
            print(f"{name}: job {remote.request_id}", flush=True)
            remote.download(str(part))
            part.replace(RAW / name)
            record(name, RAW / name, dataset, request)
            print(f"done {name}", flush=True)
            return None
        except Exception as error:  # retried; the saved job is reused
            last = str(error)
            print(f"attempt {attempt} failed for {name}: {error}", flush=True)
            time.sleep(min(30 * attempt, 600))
    return last


def fetch(group: str) -> list[str]:
    failures: list[str] = []
    missing = [item for item in CDS_FILES.get(group, []) if not done(item[0])]
    if missing:
        import cdsapi

        # queue every missing request first, so that they wait in parallel
        for name, dataset, request in missing:
            try:
                cds_job(cdsapi.Client(wait_until_complete=False).client, name, dataset, request)
            except Exception as error:  # fetch_cds retries
                print(f"could not queue {name} yet: {error}", flush=True)
    for name, dataset, request in missing:
        error = fetch_cds(name, dataset, request)
        if error:
            failures.append(f"{name}: {error}")
    for name, url in URL_FILES.get(group, []):
        if done(name):
            print(f"skip {name}", flush=True)
            continue
        part = RAW / (name + ".part")
        for attempt in range(1, 4):
            try:
                urllib.request.urlretrieve(url, part)
                part.replace(RAW / name)
                record(name, RAW / name, url, None)
                print(f"done {name}", flush=True)
                break
            except OSError as error:
                print(f"attempt {attempt} failed for {name}: {error}", flush=True)
                time.sleep(5 * attempt)
        else:
            failures.append(f"{name}: download failed")
    return failures


def main(argv: list[str]) -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for group in argv or ["gpcp", "igra_list", "hoaps", "era5"]:
        failures += fetch(group)
    for line in failures:
        print("NOT DOWNLOADED", line)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
