"""Small web service on the climate indicators.

Run: uvicorn owcc.app:app  (after owcc.run, with PYTHONPATH=src)
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

from owcc import __version__
from owcc.download import ROOT

SERVICE = ROOT / "outputs" / "service"


def create_app(folder: Path = SERVICE) -> FastAPI:
    app = FastAPI(title="Ocean water vapour indicators", version=__version__,
                  description="Research study on open data, not a product of CM SAF or DWD.")

    def indicators() -> pd.DataFrame:
        path = folder / "indicators.csv"
        if not path.exists():
            raise HTTPException(503, "indicators are not built yet: run python -m owcc.run")
        return pd.read_csv(path, parse_dates=["month"])

    def need(name: str) -> Path:
        path = folder / name
        if not path.exists():
            raise HTTPException(503, f"{name} is not built yet: run python -m owcc.run")
        return path

    @app.get("/health")
    def health() -> dict:
        return {"version": __version__, "indicators": (folder / "indicators.csv").exists()}

    @app.get("/regions")
    def regions() -> list[str]:
        return sorted(indicators()["region"].unique())

    @app.get("/indicators/{region}")
    def region_values(region: str,
                      month: str | None = Query(None, pattern=r"^\d{4}-\d{2}$")) -> list[dict]:
        table = indicators()
        table = table[table["region"] == region]
        if table.empty:
            raise HTTPException(404, "unknown region")
        if month:
            table = table[table["month"].dt.strftime("%Y-%m") == month]
            if table.empty:
                raise HTTPException(404, "month outside the record")
        table = table.assign(month=table["month"].dt.strftime("%Y-%m"))
        return table.astype(object).where(table.notna(), None).to_dict("records")

    @app.get("/bulletin", response_class=PlainTextResponse)
    def bulletin() -> str:
        return need("bulletin.md").read_text(encoding="utf-8")

    @app.get("/anomaly_map.png")
    def anomaly_map() -> FileResponse:
        return FileResponse(need("anomaly_map.png"), media_type="image/png")

    @app.get("/", response_class=HTMLResponse)
    def start() -> str:
        text = html.escape(need("bulletin.md").read_text(encoding="utf-8"))
        return ("<!doctype html><html lang='en'><meta charset='utf-8'>"
                "<title>Ocean water vapour</title><body><pre>" + text + "</pre>"
                "<img src='anomaly_map.png' alt='anomaly map' style='max-width:100%'>"
                "<p><a href='docs'>interface description</a></p></body></html>")

    return app


app = create_app()
