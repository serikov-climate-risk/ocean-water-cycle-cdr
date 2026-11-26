import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from owcc.app import create_app  # noqa: E402


@pytest.fixture
def client(tmp_path):
    pd.DataFrame({"month": ["2020-11-01", "2020-12-01"], "region": ["tropics_20"] * 2,
                  "anomaly": [0.1, 0.5], "running_12_months": [None, 0.3]}
                 ).to_csv(tmp_path / "indicators.csv", index=False)
    (tmp_path / "bulletin.md").write_text("# test <b>", encoding="utf-8")
    return TestClient(create_app(tmp_path))


def test_values_for_one_month(client):
    reply = client.get("/indicators/tropics_20", params={"month": "2020-12"})
    assert reply.status_code == 200
    assert reply.json()[0]["anomaly"] == 0.5


def test_missing_values_are_returned_as_null(client):
    assert client.get("/indicators/tropics_20").json()[0]["running_12_months"] is None


def test_unknown_region_and_bad_month_are_refused(client):
    assert client.get("/indicators/moon").status_code == 404
    assert client.get("/indicators/tropics_20", params={"month": "May"}).status_code == 422
    assert client.get("/indicators/tropics_20", params={"month": "1900-01"}).status_code == 404


def test_start_page_escapes_text(client):
    assert "&lt;b&gt;" in client.get("/").text


def test_service_says_when_results_are_missing(tmp_path):
    assert TestClient(create_app(tmp_path)).get("/regions").status_code == 503
