"""Download the ISCCP H-series monthly cloud amount as a second cloud reference.

ISCCP-Basic HGM combines geostationary imagers with the AVHRR polar orbiters, so
it is a second satellite record next to CLARA-A3, but not an independent one.
Each monthly file is read, its checksum noted and only the cloud amount kept, one
cache file per year, so an interrupted download continues with the missing years.

Usage: python -m owcc.isccp
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

import netCDF4
import numpy as np
import pandas as pd
import requests
import xarray as xr

from owcc import grid
from owcc.download import RAW, ROOT, record, write_json

BASE_URL = ("https://www.ncei.noaa.gov/data/international-satellite-cloud-climate-project-"
            "isccp-h-series-data/access/isccp-basic/hgm/")
NAME = "ISCCP-Basic.HGM.v01r00.GLOBAL.{:04d}.{:02d}.99.9999.GPC.10KM.CS00.EA1.00.nc"
YEARS = range(1988, 2017)  # the record ends in June 2017
CACHE = ROOT / "data" / "processed" / "isccp"
CHECKSUMS = ROOT / "data" / "isccp_checksums.json"
COMBINED = "isccp_hgm_cloud_amount_1988_2016.nc"
ATTEMPTS = 12


def to_grid(values: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """A global 1 degree field with longitudes 0 to 360 on the grid from 180 west."""
    if lat[0] > lat[-1]:
        values, lat = values[::-1], lat[::-1]
    if not (np.allclose(lat, grid.LAT) and np.isclose(lon[0], 0.5)):
        raise ValueError("ISCCP: unexpected grid")
    return np.roll(values, 180, axis=1).astype(np.float32)


def read_month(content: bytes) -> np.ndarray:
    with netCDF4.Dataset("member", memory=content) as data:
        values = np.ma.filled(data["cldamt"][0].astype(np.float32), np.nan)
        field = to_grid(values, np.asarray(data["lat"][:]), np.asarray(data["lon"][:]))
    if not (np.nanmin(field) >= 0 and np.nanmax(field) <= 100):
        raise ValueError("ISCCP: cloud amount outside 0 to 100 %")
    return field


def fetch_month(year: int, month: int) -> tuple[str, str, np.ndarray]:
    name = NAME.format(year, month)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = requests.get(BASE_URL + name, timeout=(30, 300),
                                    headers={"User-Agent": "owcc-fetch"})
            response.raise_for_status()
            content = response.content
            return name, hashlib.sha256(content).hexdigest(), read_month(content)
        except (requests.RequestException, OSError) as error:
            print(f"attempt {attempt} failed for {year}-{month:02d}: {error}", flush=True)
            time.sleep(min(15 * attempt, 120))
    raise RuntimeError(f"{name}: download failed")


def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    checksums = json.loads(CHECKSUMS.read_text(encoding="utf-8")) if CHECKSUMS.exists() else {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for year in YEARS:
            target = CACHE / f"{year}.npz"
            if target.exists():
                continue
            found = list(pool.map(lambda m: fetch_month(year, m), range(1, 13)))
            temporary = CACHE / f"tmp_{year}.npz"
            np.savez_compressed(temporary, cloud=np.stack([f for _, _, f in found]))
            temporary.replace(target)
            checksums.update({name: digest for name, digest, _ in found})
            write_json(CHECKSUMS, checksums)
            print(f"done {year}", flush=True)
    time_axis = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-01", freq="MS")
    values = np.concatenate([np.load(CACHE / f"{y}.npz")["cloud"] for y in YEARS])
    path = RAW / COMBINED
    xr.Dataset({"cloud_fraction": (("time", "lat", "lon"), values, {"units": "%"})},
               coords={"time": time_axis, "lat": grid.LAT, "lon": grid.LON},
               attrs={"source": BASE_URL, "checksums_of_inputs": "data/isccp_checksums.json"}
               ).to_netcdf(path, encoding={"cloud_fraction": {"zlib": True, "complevel": 4}})
    record(COMBINED, path, BASE_URL, {"variable": "cldamt", "years": [YEARS[0], YEARS[-1]]})
    print(f"done {COMBINED}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
