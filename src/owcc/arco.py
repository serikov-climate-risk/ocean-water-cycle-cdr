"""ERA5 reference fields for the retrieval sample from the public ARCO-ERA5 store.

The store on Google Cloud holds one global 0.25 degree field per hour and
variable and needs no queue or account. Only the fields needed are fetched,
averaged to the 1 degree grid and saved as one small file per day.

Each day uses four times, six hours apart. The first time moves from day to day,
so that over the sample every hour of the day occurs and the fixed local
overpass times of the satellite meet all longitudes.
"""

from __future__ import annotations

import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import xarray as xr
from numcodecs import Blosc

from owcc import grid

STORE = ("https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
         "full_37-1h-0p25deg-chunk-1.zarr-v3")
EPOCH = dt.datetime(1900, 1, 1)
VARIABLES = {
    "tcwv": "total_column_water_vapour",
    "tclw": "total_column_cloud_liquid_water",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "tp": "total_precipitation",  # accumulated over the hour that ends at the time
}
SHAPE = (721, 1440)  # latitude 90 ... -90, longitude 0 ... 359.75


def hours_for(date: dt.date, years: tuple[int, ...], days: tuple[str, ...]) -> list[int]:
    """Four UTC hours; the offset changes with year, month and day of the sample."""
    offset = (date.month - 1 + 2 * years.index(date.year)
              + 3 * days.index(f"{date.day:02d}")) % 6
    return [offset + 6 * k for k in range(4)]


def chunk_url(variable: str, date: dt.date, hour: int) -> str:
    moment = dt.datetime(date.year, date.month, date.day, hour)
    index = int((moment - EPOCH).total_seconds() // 3600)
    return f"{STORE}/{VARIABLES[variable]}/{index}.0.0"


def quarter_to_one_degree(field: np.ndarray) -> np.ndarray:
    """Average a 0.25 degree point field (north to south, from 0 east) to 1 degree cells.

    A cell uses the five points from edge to edge in each direction; the edge
    points get half the weight because they are shared with the neighbour.
    """
    weights = np.array([0.5, 1.0, 1.0, 1.0, 0.5]) / 4.0
    values = np.roll(field[::-1, :], field.shape[1] // 2, axis=1)  # south first, from 180 west
    rows = sum(w * values[k:values.shape[0] - 4 + k:4, :] for k, w in enumerate(weights))
    wrapped = np.concatenate([rows, rows[:, :4]], axis=1)
    return sum(w * wrapped[:, k:rows.shape[1] + k:4]
               for k, w in enumerate(weights)).astype(np.float32)


def download_chunk(url: str, cache: Path, session: requests.Session, tries: int = 6) -> None:
    """Fetch one chunk, continuing from the last byte after a broken connection."""
    part = cache.with_name(cache.name + ".part")
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=300) as reply:
                if reply.status_code == 416:  # the partial file does not fit
                    part.unlink()
                    raise OSError("range refused")
                reply.raise_for_status()
                if reply.status_code != 206:
                    have = 0
                length = reply.headers.get("Content-Length")
                with part.open("ab" if have else "wb") as handle:
                    for block in reply.iter_content(1 << 16):
                        handle.write(block)
            if length is not None and part.stat().st_size != have + int(length):
                raise OSError("incomplete chunk")
            part.replace(cache)
            return
        except (OSError, requests.RequestException):
            if attempt == tries:
                raise
            time.sleep(5 * attempt)


def fetch_chunk(url: str, folder: Path, session: requests.Session) -> np.ndarray:
    """One global field; finished chunks are kept until the day file is written."""
    cache = folder / (url.rsplit("/", 2)[-2] + "_" + url.rsplit("/", 1)[-1])
    if not cache.exists():
        download_chunk(url, cache, session)
    try:
        values = np.frombuffer(Blosc().decode(cache.read_bytes()), dtype="<f4")
        return values.reshape(SHAPE)
    except Exception:
        cache.unlink()
        raise


def build_day(date: dt.date, hours: list[int], target: Path, session_factory,
              workers: int = 2) -> None:
    folder = target.parent / "chunks"
    folder.mkdir(parents=True, exist_ok=True)
    wanted = [(name, hour) for name in VARIABLES for hour in hours]

    def load(item):
        name, hour = item
        url = chunk_url(name, date, hour)
        return quarter_to_one_degree(fetch_chunk(url, folder, session_factory()))

    with ThreadPoolExecutor(workers) as pool:
        fields = dict(zip(wanted, pool.map(load, wanted)))
    data = {name: (("hour", "lat", "lon"), np.stack([fields[(name, h)] for h in hours]))
            for name in VARIABLES}
    part = target.with_name(target.name + ".part")
    xr.Dataset(data, coords={"hour": hours, "lat": grid.LAT, "lon": grid.LON},
               attrs={"date": date.isoformat(), "source": STORE}
               ).to_netcdf(part, encoding={n: {"zlib": True, "complevel": 4} for n in data})
    part.replace(target)
    for name, hour in wanted:  # the day file replaces the raw chunks
        url = chunk_url(name, date, hour)
        (folder / (url.rsplit("/", 2)[-2] + "_" + url.rsplit("/", 1)[-1])).unlink(missing_ok=True)
