"""Fetch the whole input data set unattended and resume after any interruption.

Every file is written to <name>.part and continued from the last byte after a
dropped connection or a stopped process. Jobs at the Climate Data Store are
saved by ID. A rerun skips what the manifest lists, so the command can be
repeated until nothing is missing. Only one instance runs at a time.

Several files are fetched at the same time. The reference fields of the
retrieval sample come from the ARCO-ERA5 store (see owcc.arco) instead of the
queued Climate Data Store requests.

Usage: python -m owcc.fetch [--plan]
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

from owcc import arco
from owcc.download import (
    CDS_FILES, DEAD_STATES, ERA5, JOBS, MONTHS, RAW, ROOT, URL_FILES,
    done, load_jobs, record, write_json,
)

STATUS = ROOT / "data" / "fetch_status.json"
MIN_FREE_BYTES = 6e9
PARALLEL = 4  # files at the same time
CDS_POLL_SECONDS = 60
MAX_ATTEMPTS = 40
HEADERS = {"User-Agent": "owcc-fetch", "Accept-Encoding": "identity"}
MAGIC = {".nc": (b"CDF", b"\x89HDF"), ".zip": (b"PK",), ".pdf": (b"%PDF",)}

# brightness temperatures: one SSMIS sensor, two days per month
TB_SENSOR = "F16"
TB_YEARS = (2008, 2009, 2015)  # training, validation, independent test
SAMPLE_DAYS = ("05", "20")
TB_URL = "https://www.ncei.noaa.gov/data/ssmis-brightness-temperature-csu/access/FCDR-GRID"

IGRA = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive"
IGRA_SELECTION = ROOT / "data" / "igra_selection.json"
IGRA_BUDGET_BYTES = 3.5e9
IGRA_MAX_STATIONS = 30
OCEAN_REFERENCE = ROOT / "data" / "interim" / "hoaps" / "hoaps-g.r30.m01.wvpa.2008.nc"
QUEUE_WAIT_SECONDS = 600

CMSAF_DOC = "https://www.cmsaf.eu/SharedDocs/Literatur/document/2017"

DOCUMENTS = [
    ("docs/hoaps4_product_user_manual.pdf",
     f"{CMSAF_DOC}/saf_cm_dwd_pum_hoaps4_1_1_pdf.pdf?__blob=publicationFile"),
    ("docs/hoaps4_validation_report.pdf",
     f"{CMSAF_DOC}/saf_cm_dwd_val_hoaps4_1_2_pdf.pdf?__blob=publicationFile"),
    ("docs/hoaps4_atbd.pdf",
     f"{CMSAF_DOC}/saf_cm_dwd_atbd_hoaps4_2_3_pdf.pdf?__blob=publicationFile"),
    ("docs/gcos_245_ecv_requirements.pdf",
     "https://meetings.wmo.int/INFCOM-2/InformationDocuments/"
     "INFCOM-2-INF06-1(11-2)-2022-GCOS-ECVS-REQUIREMENTS_en.pdf"),
    ("docs/csu_fcdr_ssmi_algorithm_description.pdf",
     "https://www.ncei.noaa.gov/pub/data/sds/cdr/CDRs/SSMI_S_Brightness_Temperatures_CSU/"
     "AlgorithmDescriptionSSMI_01B-15.pdf"),
    ("docs/igra2-readme.txt", f"{IGRA}/doc/igra2-readme.txt"),
    ("docs/igra2-derived-format.txt", f"{IGRA}/doc/igra2-derived-format.txt"),
    ("nao_monthly.txt",
     "https://www.cpc.ncep.noaa.gov/products/precip/CWlink/pna/norm.nao.monthly.b5001.current.ascii"),
    ("remss_merged_vapour_1988_2025.nc",
     "https://data.remss.com/vapor/monthly_1deg/merged_vapor_1988-2025.nc"),
]


class QueueFull(RuntimeError):
    """The server refused a job because too many are queued; not a failure."""


@dataclass(frozen=True)
class Item:
    name: str
    url: str | None = None
    dataset: str | None = None
    request: dict | None = None
    day: dt.date | None = None  # reference fields of one day from ARCO-ERA5


def _netcdf(**keys) -> dict:
    return {**keys, "data_format": "netcdf", "download_format": "unarchived"}


def cds_items() -> list[Item]:
    """Requests that only the Climate Data Store can serve, in order of need."""
    items = [Item(name, dataset=dataset, request=request)
             for name, dataset, request in CDS_FILES["era5"]]
    for first, last in ((1988, 1997), (1998, 2007), (2008, 2017), (2018, 2020)):
        items.append(Item(
            f"clara_a3_cloud_fraction_{first}_{last}.zip",
            dataset="satellite-cloud-properties",
            request={
                "product_family": "clara_a3", "origin": "eumetsat",
                "climate_data_record_type": "thematic_climate_data_record",
                "time_aggregation": "monthly_mean", "variable": ["cloud_fraction"],
                "year": [str(y) for y in range(first, last + 1)], "month": MONTHS,
                "day": ["01"],
            }))
    return items


def arco_items(day: str) -> list[Item]:
    """Reference days: every month of each year, so a partial sample is balanced."""
    return [Item(f"arco/era5_{year}{month}{day}.nc",
                 day=dt.date(year, int(month), int(day)))
            for month in MONTHS for year in TB_YEARS]


def family(item: Item) -> str:
    """Datasets that share a queue limit: all of ERA5 counts as one."""
    return "era5" if "era5" in item.dataset else item.dataset


def parse_stations(text: str) -> list[dict]:
    """Read the fixed-width IGRA2 station list."""
    stations = []
    for line in text.splitlines():
        if len(line) < 82 or not line[12:20].strip():  # one entry has no position
            continue
        stations.append({
            "id": line[0:11], "lat": float(line[12:20]), "lon": float(line[21:30]),
            "name": line[41:71].strip(), "first": int(line[72:76]),
            "last": int(line[77:81]), "count": int(line[82:88]),
        })
    return stations


def land_fraction(mask: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                  at_lat: float, at_lon: float, half_width: float = 3.0) -> float:
    rows = np.abs(lat - at_lat) <= half_width
    distance = (lon - at_lon + 180.0) % 360.0 - 180.0
    columns = np.abs(distance) <= half_width
    return float(mask[np.ix_(rows, columns)].mean())


def pick_spread(candidates: list[dict], band: float = 20.0) -> list[dict]:
    """Order stations so that every latitude band is served in turn."""
    bands: dict[int, list[dict]] = {}
    for station in sorted(candidates, key=lambda s: -s["count"]):
        bands.setdefault(int(station["lat"] // band), []).append(station)
    ordered: list[dict] = []
    while any(bands.values()):
        for key in sorted(bands):
            if bands[key]:
                ordered.append(bands[key].pop(0))
    return ordered


def select_stations(session: requests.Session) -> list[dict]:
    """Small-island and open-coast radiosonde stations with long records."""
    if IGRA_SELECTION.exists():
        return json.loads(IGRA_SELECTION.read_text(encoding="utf-8"))
    import xarray as xr

    # ocean cells of the satellite record: valid in at least one month of 2008
    with xr.open_dataset(OCEAN_REFERENCE) as data:
        mask = np.isnan(data["wvpa"].values).all(axis=0).astype(float)
        lat, lon = data["lat"].values, data["lon"].values
    stations = parse_stations((RAW / "igra2-station-list.txt").read_text(encoding="utf-8"))
    candidates = []
    for station in stations:
        if abs(station["lat"]) > 75 or station["first"] > 1990 or station["last"] < 2020:
            continue
        if station["count"] < 10000:
            continue
        station["land_fraction"] = round(
            land_fraction(mask, lat, lon, station["lat"], station["lon"]), 3)
        if station["land_fraction"] <= 0.15:
            candidates.append(station)
    chosen, total = [], 0
    for station in pick_spread(candidates):
        url = f"{IGRA}/access/derived-por/{station['id']}-drvd.txt.zip"
        head = session.head(url, timeout=60, allow_redirects=True)
        if head.status_code == 404:
            continue
        head.raise_for_status()
        size = int(head.headers["Content-Length"])
        if total + size > IGRA_BUDGET_BYTES:
            continue
        total += size
        chosen.append({**station, "url": url, "bytes": size})
        if len(chosen) == IGRA_MAX_STATIONS:
            break
    write_json(IGRA_SELECTION, chosen)
    print(f"selected {len(chosen)} of {len(candidates)} island stations, "
          f"{total / 1e9:.1f} GB", flush=True)
    return chosen


def tb_items(day: str) -> list[Item]:
    items = []
    for month in MONTHS:
        for year in TB_YEARS:
            file = f"CSU_SSMIS_FCDR-GRID_V02R00_{TB_SENSOR}_D{year}{month}{day}.nc"
            items.append(Item(f"tb/{file}", url=f"{TB_URL}/{year}/{file}"))
    return items


def http_items(session: requests.Session) -> list[Item]:
    """Open downloads: the retrieval sample (first sample day of each month, which
    gives twelve days a year), then the radiosonde files from the smallest up."""
    items = [Item(name, url=url) for group in ("gpcp", "igra_list")
             for name, url in URL_FILES[group]]
    items += [Item(name, url=url) for name, url in DOCUMENTS]
    items += tb_items(SAMPLE_DAYS[0]) + arco_items(SAMPLE_DAYS[0])
    if OCEAN_REFERENCE.exists() and done("igra2-station-list.txt"):
        try:
            items += [Item(f"igra/{s['id']}-drvd.txt.zip", url=s["url"])
                      for s in sorted(select_stations(session), key=lambda s: s["bytes"])]
        except (requests.RequestException, OSError) as error:
            print(f"station selection postponed: {error}", flush=True)
    return items


def download(url: str, target: Path, session: requests.Session) -> None:
    """Download to target, continuing an existing .part file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with session.get(url, headers=headers, stream=True, timeout=180) as reply:
        if reply.status_code == 416:  # the partial file does not fit: start again
            part.unlink()
            raise OSError("range refused, partial file removed")
        reply.raise_for_status()
        if reply.status_code != 206:
            have = 0
        length = reply.headers.get("Content-Length")
        with part.open("ab" if have else "wb") as handle:
            for block in reply.iter_content(1 << 18):
                handle.write(block)
    size = part.stat().st_size
    if length is not None and size != have + int(length):
        raise OSError(f"incomplete: {size} of {have + int(length)} bytes")
    expected = MAGIC.get(target.suffix)
    if expected:
        with part.open("rb") as handle:
            start = handle.read(4)
        if not start.startswith(expected):
            part.unlink()
            raise OSError(f"unexpected content for {target.suffix}: {start!r}")
    part.replace(target)


def fetch_cds(item: Item, client, session: requests.Session) -> bool:
    """Advance one Climate Data Store item; True once the file is on disk."""
    saved = load_jobs().get(item.name)
    if not saved or saved["request"] != item.request:
        remote = client.submit(item.dataset, item.request)
        jobs = load_jobs()
        jobs[item.name] = {"id": remote.request_id, "request": item.request}
        write_json(JOBS, jobs)
        print(f"queued {item.name}: job {remote.request_id}", flush=True)
        return False
    try:
        remote = client.get_remote(saved["id"])
        status = remote.status
    except requests.HTTPError as error:
        if error.response is None or error.response.status_code != 404:
            raise
        status = "deleted"
    if status in DEAD_STATES:
        reason = ""
        if status in ("failed", "rejected"):
            try:
                remote.get_results()
            except Exception as error:  # the text explains why the job failed
                reason = str(error)
        jobs = load_jobs()
        jobs.pop(item.name, None)
        write_json(JOBS, jobs)
        if "queued requests" in reason:
            raise QueueFull(reason)
        raise RuntimeError(f"job {status} {reason}".strip())
    if status != "successful":
        return False
    results = remote.get_results()
    target = RAW / item.name
    download(results.location, target, session)
    if target.stat().st_size != results.content_length:
        target.unlink()
        raise OSError("size differs from the size stated by the server")
    record(item.name, target, item.dataset, item.request)
    return True


def single_instance():
    """Hold an operating system lock that is released when the process ends."""
    (ROOT / "data").mkdir(exist_ok=True)
    handle = (ROOT / "data" / "fetch.lock").open("a+")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("another fetch is already running") from None
    return handle


def say(text: str) -> None:
    print(f"{datetime.now():%d.%m %H:%M:%S} {text}", flush=True)


_local = threading.local()


def thread_session() -> requests.Session:
    """One connection pool per thread."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers.update(HEADERS)
    return _local.session


def obtain(item: Item) -> tuple[str, dict | None]:
    """Fetch one open item (in a worker thread); return its source for the manifest."""
    target = RAW / item.name
    if item.day:
        hours = arco.hours_for(item.day, TB_YEARS, SAMPLE_DAYS)
        arco.build_day(item.day, hours, target, thread_session)
        return arco.STORE, {"date": item.day.isoformat(), "hours": hours,
                            "variables": list(arco.VARIABLES)}
    session = thread_session()
    complete = False
    if target.exists():  # a finished file that is not yet in the manifest
        head = session.head(item.url, timeout=60, allow_redirects=True)
        complete = head.headers.get("Content-Length") == str(target.stat().st_size)
    if not complete:
        download(item.url, target, session)
    return item.url, None


def run() -> int:
    import cdsapi

    lock = single_instance()
    session = requests.Session()
    session.headers.update(HEADERS)
    client = None
    state: dict[str, dict] = {}

    def failure(item: Item, error: Exception) -> None:
        entry = state.setdefault(item.name, {"attempts": 0, "next": 0.0, "error": None})
        if isinstance(error, QueueFull):
            entry["next"] = time.time() + QUEUE_WAIT_SECONDS
            say(f"queue full, {item.name} waits")
            return
        entry["attempts"] += 1
        entry["next"] = time.time() + min(60 * entry["attempts"], 900)
        entry["error"] = str(error)[:500]
        say(f"attempt {entry['attempts']} failed for {item.name}: {entry['error']}")

    running: dict = {}  # future -> item
    last_poll = 0.0
    with ThreadPoolExecutor(PARALLEL) as pool:
        while True:
            cds, web = cds_items(), http_items(session)
            waiting = [i for i in cds + web if not done(i.name)
                       and state.get(i.name, {}).get("attempts", 0) < MAX_ATTEMPTS]
            write_json(STATUS, {
                "updated": datetime.now().isoformat(timespec="seconds"),
                "complete": sum(done(i.name) for i in cds + web),
                "planned": len(cds + web),
                "waiting": [i.name for i in waiting],
                "errors": {k: v["error"] for k, v in state.items()
                           if v["error"] and not done(k)},
            })
            if not waiting and not running:
                break
            if shutil.disk_usage(ROOT).free < MIN_FREE_BYTES:
                say("stopped: less than 6 GB free on the disk")
                return 2
            due = [i for i in waiting if state.get(i.name, {}).get("next", 0) <= time.time()]
            if time.time() - last_poll >= CDS_POLL_SECONDS:
                last_poll = time.time()
                saved = load_jobs()
                busy = {family(i) for i in waiting if i.dataset and i.name in saved}
                # the large cloud files wait until the other open files are in
                needed_first = any(not i.dataset and not i.name.startswith("docs/")
                                   for i in waiting)
                for item in (i for i in due if i.dataset):
                    if needed_first and item.name.startswith("clara"):
                        continue
                    if item.name not in load_jobs():
                        if family(item) in busy:  # one queued job per family
                            continue
                        busy.add(family(item))
                    try:
                        if client is None:
                            client = cdsapi.Client(wait_until_complete=False, quiet=True,
                                                   progress=False).client
                        if fetch_cds(item, client, session):
                            say(f"done {item.name}")
                    except Exception as error:  # every failure is retried later
                        failure(item, error)
            active = {i.name for i in running.values()}
            for item in (i for i in due if not i.dataset and i.name not in active):
                if len(running) >= PARALLEL:
                    break
                if not done(item.name):
                    running[pool.submit(obtain, item)] = item
            if not running:
                time.sleep(30)
                continue
            finished, _ = wait(running, timeout=30, return_when=FIRST_COMPLETED)
            for future in finished:
                item = running.pop(future)
                try:
                    source, request = future.result()
                    record(item.name, RAW / item.name, source, request)  # main thread only
                    say(f"done {item.name}")
                except Exception as error:
                    failure(item, error)
    missing = [i.name for i in cds_items() + http_items(session) if not done(i.name)]
    for name in missing:
        say(f"NOT DOWNLOADED {name}: {state.get(name, {}).get('error')}")
    lock.close()
    return 1 if missing else 0


def main(argv: list[str]) -> int:
    if "--plan" in argv:
        session = requests.Session()
        session.headers.update(HEADERS)
        for item in cds_items() + http_items(session):
            print("done   " if done(item.name) else "missing", item.name)
        return 0
    return run()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
