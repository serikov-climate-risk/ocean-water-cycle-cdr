import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
import requests

from owcc import fetch

CONTENT = b"CDF" + bytes(range(256)) * 4000


class Handler(BaseHTTPRequestHandler):
    cut_first = True

    def do_GET(self):
        start = 0
        if "Range" in self.headers:
            start = int(self.headers["Range"].split("=")[1].rstrip("-"))
        body = CONTENT[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if Handler.cut_first:  # drop the connection half way through
            Handler.cut_first = False
            body = body[: len(body) // 2]
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def url():
    Handler.cut_first = True
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/file.nc"
    server.shutdown()


def test_download_resumes_after_a_dropped_connection(url, tmp_path):
    target = tmp_path / "file.nc"
    session = requests.Session()
    with pytest.raises((OSError, requests.RequestException)):
        fetch.download(url, target, session)
    part = tmp_path / "file.nc.part"
    assert 0 < part.stat().st_size < len(CONTENT)
    fetch.download(url, target, session)
    assert target.read_bytes() == CONTENT
    assert not part.exists()


def test_wrong_content_is_rejected(url, tmp_path):
    Handler.cut_first = False
    with pytest.raises(OSError, match="unexpected content"):
        fetch.download(url, tmp_path / "file.pdf", requests.Session())
    assert not list(tmp_path.iterdir())


def test_land_fraction_wraps_around_the_date_line():
    lat = np.arange(-2.0, 3.0)
    lon = np.arange(0.0, 360.0)
    mask = np.zeros((lat.size, lon.size))
    mask[:, 359] = 1.0
    assert fetch.land_fraction(mask, lat, lon, 0.0, 0.0, half_width=1.0) == pytest.approx(1 / 3)


def test_station_order_serves_every_latitude_band_in_turn():
    stations = [{"lat": 1.0, "count": 9}, {"lat": 2.0, "count": 8}, {"lat": 45.0, "count": 1}]
    assert [s["count"] for s in fetch.pick_spread(stations)] == [9, 1, 8]


def test_station_list_columns():
    line = ("ACM00078861  17.1170  -61.7830   10.0    COOLIDGE FIELD (UA)            "
            "1947 1993  13896")
    station = fetch.parse_stations(line)[0]
    assert station["id"] == "ACM00078861"
    assert station["lat"] == pytest.approx(17.117)
    assert (station["first"], station["last"], station["count"]) == (1947, 1993, 13896)
