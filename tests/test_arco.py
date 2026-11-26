import datetime as dt

import numpy as np

from owcc import arco, grid
from owcc.fetch import SAMPLE_DAYS, TB_YEARS, arco_items

LAT = np.arange(90.0, -90.01, -0.25)
LON = np.arange(0.0, 360.0, 0.25)


def test_averaging_keeps_position():
    north = arco.quarter_to_one_degree(np.broadcast_to(LAT[:, None], arco.SHAPE))
    assert north.shape == (180, 360)
    assert np.allclose(north[:, 5], grid.LAT)
    signed = (LON + 180) % 360 - 180
    east = arco.quarter_to_one_degree(np.broadcast_to(signed[None, :], arco.SHAPE))
    assert np.allclose(east[0, :-1], grid.LON[:-1])


def test_every_hour_of_the_day_occurs_in_the_sample():
    hours = set()
    for item in arco_items(SAMPLE_DAYS[0]):
        hours.update(arco.hours_for(item.day, TB_YEARS, SAMPLE_DAYS))
    assert hours == set(range(24))


def test_chunk_index_counts_hours_from_1900():
    url = arco.chunk_url("tcwv", dt.date(1900, 1, 2), 3)
    assert url.endswith("total_column_water_vapour/27.0.0")


def test_a_broken_chunk_download_is_continued(tmp_path, monkeypatch):
    content = bytes(range(256)) * 1000
    asked = []

    class Reply:
        def __init__(self, start, cut):
            self.status_code = 206 if start else 200
            self.body = content[start:]
            self.headers = {"Content-Length": str(len(self.body))}
            self.cut = cut

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield self.body[: len(self.body) // 2] if self.cut else self.body

    class Session:
        def get(self, url, headers, **options):
            start = int(headers["Range"][6:-1]) if "Range" in headers else 0
            asked.append(start)
            return Reply(start, cut=len(asked) == 1)

    monkeypatch.setattr(arco.time, "sleep", lambda seconds: None)
    arco.download_chunk("u", tmp_path / "chunk", Session())
    assert (tmp_path / "chunk").read_bytes() == content
    assert asked == [0, len(content) // 2]
