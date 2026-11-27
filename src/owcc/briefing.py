"""German summary and slides, filled with the numbers of the current result tables.

Nothing is typed by hand: a rerun after new data changes the text with the
tables. Parts whose stage has not run are left out and named as open.

Usage: python -m owcc.briefing  (after the other stages)
"""

from __future__ import annotations

import json

import pandas as pd

from owcc import __version__
from owcc.download import ROOT

OUTPUTS = ROOT / "outputs"
OUT = OUTPUTS / "briefing"
NAMES = {"global_70": "global (70° S bis 70° N)", "tropics_20": "Tropen",
         "north_atlantic": "Nordatlantik", "north_pacific": "Nordpazifik",
         "hoaps": "HOAPS", "era5": "ERA5", "remss": "RSS"}
DECISIONS = {"release": "Freigabe",
             "release with documented limitations": "Freigabe mit dokumentierten Grenzen",
             "hold": "keine Freigabe"}
RATINGS = {"goal": "Ziel erreicht", "breakthrough": "Breakthrough erreicht",
           "threshold": "Mindestanforderung erreicht", "not met": "nicht erfüllt",
           "inconclusive": "nicht entscheidbar", "not testable": "nicht prüfbar"}


def number(value: float, digits: int = 2, sign: bool = False) -> str:
    """German number format with a decimal comma."""
    text = f"{value:{'+' if sign else ''}.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("+-")  # no "-0,00"
    # a real minus sign, so that no line breaks between the sign and the number
    return text.replace(".", ",").replace("-", "−")


def table(path: str) -> pd.DataFrame | None:
    target = OUTPUTS / path
    return pd.read_csv(target) if target.exists() else None


def load_json(path: str) -> dict | None:
    target = OUTPUTS / path
    return json.loads(target.read_text(encoding="utf-8")) if target.exists() else None


def trend_rows() -> list[list[str]]:
    trends = table("vapour/trends.csv")
    trends = trends[trends["period"] == "1988-2020"]
    rows = [["Region", "HOAPS", "ERA5", "RSS"]]
    for region, group in trends.groupby("region", sort=False):
        values = {r.record: f"{number(r.per_decade)} ({number(r.low)} bis {number(r.high)})"
                  for r in group.itertuples()}
        rows.append([NAMES[region], values["hoaps"], values["era5"], values["remss"]])
    return rows


def break_sentence() -> str:
    breaks = table("satellites/breaks_and_satellites.csv")
    near = breaks["satellite_changes_nearby"].notna() & (breaks["satellite_changes_nearby"] != "")
    expected = float(breaks["share_of_months_near_a_change"].mean()) * len(breaks)
    return (f"{int(near.sum())} von {len(breaks)} signifikanten Sprüngen in den Differenzreihen "
            f"liegen höchstens drei Monate neben einem Satellitenwechsel (zufällig zu erwarten: "
            f"etwa {number(expected, 1)}). Das ist ein Hinweis, kein Beweis.")


def retrieval_rows() -> list[list[str]] | None:
    metrics = table("retrieval/metrics.csv")
    summary = load_json("retrieval/summary.json")
    if metrics is None or summary is None:
        return None
    labels = {"water_vapour": "Wasserdampf (kg/m²)", "wind_speed": "Wind (m/s)",
              "cloud_water": "Wolkenwasser (kg/m²)"}
    rows = [["Größe", "RMSE, 7 Kanäle", "Korrelation", "RMSE ohne 91 GHz"]]
    for target, label in labels.items():
        found = []
        for channels in ("seven_channels", "without_91ghz"):
            model = summary["channel_sets"][channels]["chosen"][target]
            row = metrics[(metrics.channels == channels) & (metrics.target == target)
                          & (metrics.model == model) & (metrics.years == "test_same_days")
                          & (metrics.subset == "all")]
            found.append(row.iloc[0])
        digits = 3 if target == "cloud_water" else 2
        rows.append([label, number(found[0].rmse, digits),
                     number(found[0].correlation, 3 if found[0].correlation > 0.99 else 2),
                     number(found[1].rmse, digits)])
    return rows


def rain_sentence() -> str | None:
    detection = table("retrieval/rain_detection.csv")
    summary = load_json("retrieval/summary.json")
    if detection is None or summary is None:
        return None
    row = detection[(detection.channels == "seven_channels") & (detection.model == "boosting")
                    & (detection.years == "test")].iloc[0]
    rate = summary["channel_sets"]["seven_channels"]["rain_rate"]
    interval = summary["channel_sets"]["seven_channels"]["interval"]
    return (f"Niederschlag: Trefferquote {number(100 * row.probability_of_detection, 0)} %, "
            f"Fehlalarmanteil {number(100 * row.false_alarm_ratio, 0)} %, Korrelation der "
            f"Intensität {number(rate['correlation'])}. Das 80-%-Unsicherheitsintervall des "
            f"Wasserdampfs enthält {number(100 * interval['coverage'], 0)} % der Testwerte.")


def sonde_sentence() -> str | None:
    summary = table("radiosondes/summary.csv")
    if summary is None:
        return None
    row = summary[summary.record == "hoaps"].iloc[0]
    return (f"Radiosonden ({int(row.stations)} Inselstationen, Boden bis 500 hPa): Korrelation "
            f"der HOAPS-Anomalien im Median {number(row.correlation)}.")


def quality_rows() -> list[list[str]]:
    detection = table("quality/detection.csv")
    labels = {"climatology": "Klimatologie", "neighbours": "Nachbarzellen",
              "forest": "Isolation Forest", "climatology_and_neighbours": "beides zusammen"}
    chosen = detection[(detection.quantity == "precipitation") & (detection["size"] == 8.0)]
    rows = [["Prüfverfahren (Niederschlag, 8 Sigma)", "Einzelfehler", "Blockfehler"]]
    for detector, label in labels.items():
        values = chosen[chosen.detector == detector].set_index("pattern")["share_found"]
        rows.append([label, f"{number(100 * values['single'], 0)} %",
                     f"{number(100 * values['block'], 0)} %"])
    return rows


def gcos_rows() -> list[list[str]]:
    matrix = table("requirements/matrix.csv")
    chosen = matrix[matrix["product"] == "vapour"]
    labels = {"horizontal_resolution": "räumliche Auflösung",
              "temporal_resolution": "zeitliche Auflösung", "timeliness": "Aktualität",
              "uncertainty_2sigma": "Unsicherheit (2 Sigma)",
              "stability_per_decade": "Stabilität je Jahrzehnt"}
    rows = [["Wasserdampf, GCOS-245", "Bewertung"]]
    for quantity, group in chosen.groupby("quantity", sort=False):
        if quantity == "stability_per_decade":
            group = group[group.evidence.str.contains("global")]
        if quantity in ("stability_per_decade", "uncertainty_2sigma"):
            text = "; ".join(
                f"gegen {'RSS' if 'remss' in row.evidence else 'ERA5'}: {RATINGS[row.rating]}"
                for row in group.itertuples())
        else:
            text = ", ".join(dict.fromkeys(RATINGS[r] for r in group.rating))
        rows.append([labels[quantity], text])
    return rows


def cloud_rows() -> list[list[str]] | None:
    clouds = table("clouds/summary.csv")
    if clouds is None:
        return None
    rows = [["Region", "Bedeckung (%)", "Trend (Prozentpunkte je Jahrzehnt)",
             "Korrelation mit Wasserdampf"]]
    for row in clouds.itertuples():
        rows.append([NAMES[row.region], number(row.mean_percent, 0),
                     f"{number(row.trend_per_decade)} ({number(row.low)} bis {number(row.high)})",
                     number(row.correlation_with_water_vapour)])
    return rows


CLOUD_LIMIT = ("CLARA-A3 allein: ohne unabhängige Referenz ist offen, wie viel vom Trend "
               "auf die Instrumente und Umlaufbahnen zurückgeht.")


def sensitivity_sentence() -> str | None:
    slopes = table("forward/sensitivity.csv")
    if slopes is None:
        return None
    median = slopes.groupby("channel")["kelvin_per_kg_m2"].median().sort_values(ascending=False)
    first = ", ".join(f"{name} ({number(value)} K je kg/m²)"
                      for name, value in median.head(2).items())
    return (f"Am empfindlichsten für Wasserdampf (Median über vier Standardatmosphären, "
            f"ruhige See): {first}.")


def step_sentence() -> str | None:
    variants = table("homogeneity/trend_variants.csv")
    if variants is None:
        return None
    here = variants[variants.region == "global_70"].set_index("variant")
    trend = here["per_decade"]
    text = (f"Sensitivitätstest global (keine Korrektur), HOAPS in kg/m² je Jahrzehnt: wie "
            f"freigegeben {number(trend['as released'])}, ohne die Sprünge gegen ERA5 "
            f"{number(trend['steps against era5 removed'])}, ohne die Sprünge gegen RSS "
            f"{number(trend['steps against remss removed'])}.")
    cut = here[here.index.str.startswith("from ")]
    if len(cut):
        year, month = cut.index[0].removeprefix("from ").split("-")
        row = cut.iloc[0]
        text += (f" Ab {month}/{year}: HOAPS {number(row['per_decade'])}, ERA5 "
                 f"{number(row['era5_same_months'])}, RSS {number(row['remss_same_months'])}.")
    return text


def method_rows() -> list[list[str]] | None:
    metrics = table("onedvar/metrics.csv")
    if metrics is None:
        return None
    labels = {"background": "Hintergrund (Klimatologie)", "onedvar": "vereinfachtes 1D-Var",
              "statistical": "Regression, mit ERA5 trainiert", "era5": "ERA5"}
    chosen = metrics[metrics.subset == "all"].copy()
    chosen["year"] = chosen["year"].astype(str)
    chosen = chosen.set_index(["method", "year"])
    rows = [["Wasserdampf gegen Sonden (kg/m²)", "RMSE 2009", "RMSE 2015", "RMSE beide",
             "Bias beide"]]
    for method, label in labels.items():
        rows.append([label,
                     *(number(chosen.loc[(method, y), "rmse"]) for y in ("2009", "2015", "both")),
                     number(chosen.loc[(method, "both"), "bias"], sign=True)])
    return rows


def onedvar_sentences() -> list[str]:
    summary = load_json("onedvar/summary.json")
    departures = table("onedvar/departures.csv")
    if summary is None or departures is None:
        return []
    test = departures[departures["sample"] != "training 2008"].set_index("channel")
    before = test["mean_before"]
    return [
        f"{summary['test']} Testfälle (2009, 2015) an {summary['stations']} Inselstationen; "
        f"Anpassung nur mit {summary['training']} Fällen aus 2008.",
        f"Gemessen minus simuliert ohne Anpassung (Testfälle): 19V {number(before['19v'], 1)} K, "
        f"19H {number(before['19h'], 1)} K; in H-Polarisation wächst die Abweichung mit dem Wind "
        "(ebene See im Modell).",
        f"Die angegebene Unsicherheit des 1D-Var ist zu klein: Nur "
        f"{number(100 * summary['share_within_one_stated_sigma'], 0)} % der Fehler liegen "
        "innerhalb einer Standardabweichung.",
        "Gleiches Prinzip wie bei HOAPS (1D-Var), stark vereinfacht; nicht das HOAPS-Verfahren."]


def drift_rows() -> list[list[str]] | None:
    networks = table("drift/networks.csv")
    if networks is None:
        return None
    labels = {"US Pacific islands": "US-Stationen im Pazifik",
              "French stations in the Pacific": "französische Stationen im Pazifik",
              "Japan": "Japan", "Australia and New Zealand": "Australien und Neuseeland"}
    rows = [["Stationsnetz (Median, kg/m² je Jahrzehnt)", "Stationen", "HOAPS", "ERA5", "RSS"]]
    for row in networks.itertuples():
        rows.append([labels[row.network], str(row.stations),
                     number(row.median_drift_hoaps, sign=True),
                     number(row.median_drift_era5, sign=True),
                     number(row.median_drift_remss, sign=True)])
    return rows


def drift_sentences() -> list[str]:
    summary = load_json("drift/summary.json")
    if summary is None:
        return []
    shared = min(summary["correlation_of_station_drifts"].values())
    return [
        f"Die Drift je Station ist in allen drei Datensätzen fast gleich (Korrelation über "
        f"{summary['stations']} Stationen mindestens {number(shared)}).",
        f"Dokumentierte Änderungen erklären sie nicht: Nur bei "
        f"{summary['stations_documented_better_than_95_percent_of_random']} von "
        f"{summary['stations_with_documented_changes']} Stationen passen die dokumentierten "
        "Zeitpunkte besser als 95 % zufälliger Zeitpunkte.",
        "Offen bleibt, ob die Stationsreihe oder der Vergleich Punkt gegen Fläche die Ursache "
        "ist."]


def cloud_limit() -> str:
    trends = table("clouds/reference_trends.csv")
    if trends is None:
        return CLOUD_LIMIT
    values = trends.set_index(["region", "record"])["per_decade"]
    parts = ", ".join(
        f"{NAMES[region].split(' (')[0]} {number(values[region, 'clara'])} gegen "
        f"{number(values[region, 'isccp'])}" for region in trends["region"].unique())
    return (f"Zweite Quelle ISCCP H, 1988-2016, Trend CLARA-A3 gegen ISCCP (Prozentpunkte je "
            f"Jahrzehnt): {parts}. Auch ISCCP nutzt AVHRR und ist keine unabhängige Wahrheit.")


def extreme_sentence() -> str | None:
    largest = table("extremes/largest_precipitation.csv")
    if largest is None:
        return None
    high = int((largest.label == "also high in a reference").sum())
    return (f"Die {len(largest)} größten monatlichen Niederschlagswerte einzeln geprüft: Bei "
            f"{high} zeigen auch ERA5 oder GPCP hohe Werte, bei {len(largest) - high} nur die "
            "Umgebung in HOAPS.")


def open_points() -> list[str]:
    points = [
        "ERA5 assimiliert Satelliten- und Sondendaten; RSS nutzt dieselben Instrumente "
        "wie HOAPS. Kein Vergleich ist völlig unabhängig.",
        "Das Retrieval wird gegen ERA5 trainiert und geprüft, nur mit einem Sensor (SSMIS F16).",
        "Das 1D-Var ist stark vereinfacht: fünf Kanäle, ebene See mit angepasstem Windterm, "
        "keine Streuung.",
        "Nutzerprofile sind Annahmen; es wurden noch keine Nutzenden befragt.",
    ]
    for path, text in (("radiosondes/summary.csv", "Radiosondenvergleich offen."),
                       ("clouds/summary.csv", "Auswertung der Wolkendaten offen."),
                       ("retrieval/metrics.csv", "Retrieval offen.")):
        if not (OUTPUTS / path).exists():
            points.append(text)
    return points


def markdown_table(rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])] + [
        "| " + " | ".join(row) + " |" for row in rows[1:]] + [""]


def summary_text(decision: str) -> str:
    lines = ["# Kurzfassung: Wasserdampf und Niederschlag über dem Ozean", "",
             f"Eigene Studie auf offenen Daten, Version {__version__}; kein Produkt von "
             "CM SAF oder DWD.", "",
             "**Frage.** Sind die Trends im Satellitendatensatz HOAPS 4.0 belastbar, erfüllt "
             "er die GCOS-Anforderungen und wie lässt er sich automatisch prüfen und "
             "freigeben?", "", f"**Freigabeentscheidung: {DECISIONS[decision]}.**", "",
             "## Wasserdampftrends 1988-2020 (kg/m² je Jahrzehnt, 95-%-Intervall)", ""]
    lines += markdown_table(trend_rows())
    lines += [break_sentence(), ""]
    if step_sentence():
        lines += [step_sentence(), ""]
    sondes = sonde_sentence()
    if sondes:
        lines += [sondes, ""]
    rows = retrieval_rows()
    if rows:
        lines += ["## Retrieval aus Mikrowellenmessungen (Testjahr 2015, gleiche Tage)", ""]
        lines += markdown_table(rows) + [rain_sentence(), ""]
    methods = method_rows()
    if methods:
        lines += ["## Strahlungstransport und 1D-Var an Inselstationen", ""]
        lines += markdown_table(methods) + [f"- {t}" for t in onedvar_sentences()] + [""]
    if drift_rows():
        lines += ["## Woher kommt die Drift gegen Radiosonden?", ""]
        lines += markdown_table(drift_rows()) + [f"- {t}" for t in drift_sentences()] + [""]
    clouds = cloud_rows()
    if clouds:
        lines += ["## Wolkenbedeckung aus CLARA-A3, 1988-2020", ""]
        lines += markdown_table(clouds) + [cloud_limit(), ""]
    lines += ["## Qualitätskontrolle: Anteil gefundener eingebauter Fehler", ""]
    lines += markdown_table(quality_rows())
    if extreme_sentence():
        lines += [extreme_sentence(), ""]
    lines += ["## Anforderungen", ""] + markdown_table(gcos_rows())
    lines += ["## Grenzen", ""] + [f"- {p}" for p in open_points()] + [""]
    return "\n".join(lines)


def slides(decision: str) -> None:
    from pptx import Presentation
    from pptx.util import Inches, Pt

    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    deck.core_properties.author = "Serikov Michael"
    deck.core_properties.title = "Wasserdampf und Niederschlag über dem Ozean"

    def slide(title: str, bullets: list[str] = (), rows=None, picture: str | None = None):
        page = deck.slides.add_slide(deck.slide_layouts[5])
        page.shapes.title.text = title
        page.shapes.title.text_frame.paragraphs[0].font.size = Pt(28)
        top = 1.6
        if rows:
            height = 0.45 * len(rows)
            grid = page.shapes.add_table(len(rows), len(rows[0]), Inches(0.6), Inches(top),
                                         Inches(12.1), Inches(height)).table
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    cell = grid.cell(i, j)
                    cell.text = value
                    cell.text_frame.paragraphs[0].font.size = Pt(14)
            top += height + 0.3
        if picture and (OUTPUTS / picture).exists():
            width = 6.4 if bullets else 10.0
            left = 6.6 if bullets else 1.6
            image = page.shapes.add_picture(str(OUTPUTS / picture), Inches(left), Inches(top),
                                            width=Inches(width))
            available = deck.slide_height - Inches(top) - Inches(0.2)
            if image.height > available:
                scale = available / image.height
                image.width, image.height = int(image.width * scale), int(available)
        if bullets:
            width = 5.8 if picture else 12.1
            box = page.shapes.add_textbox(Inches(0.6), Inches(top), Inches(width),
                                          Inches(7.3 - top))
            frame = box.text_frame
            frame.word_wrap = True
            for i, text in enumerate(bullets):
                paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
                paragraph.text = "• " + text
                paragraph.font.size = Pt(16)
                paragraph.space_after = Pt(8)

    slide("Wasserdampf und Niederschlag über dem Ozean", [
        "Frage: Sind die Trends in HOAPS 4.0 belastbar und wie lässt sich der Datensatz "
        "automatisch prüfen und freigeben?",
        "Daten: HOAPS, ERA5, RSS, GPCP, SSMIS-Helligkeitstemperaturen, Radiosonden, CLARA-A3, "
        "ISCCP",
        "Eigene Studie auf offenen Daten, kein Produkt von CM SAF oder DWD"])
    slide("Eine Kette von der Anforderung bis zur Freigabe", [
        "Anforderungen (GCOS-245, Nutzerprofile) mit prüfbaren Kriterien",
        "Laden mit Prüfsummen, Fortsetzen nach Abbrüchen, ein Befehl für alle Ergebnisse",
        "Retrieval, 1D-Var, Qualitätskontrolle, Vergleich, Sprünge, Radiosonden",
        "Klimadienst: Normalwerte, Indikatoren, Bulletin, Webdienst",
        "Python, C++, Fortran, R; Tests und automatische Prüfungen mit git"])
    slide("Wasserdampftrends 1988-2020 (kg/m² je Jahrzehnt)", rows=trend_rows(),
          bullets=["Klammern: 95-%-Intervall unter Berücksichtigung der Autokorrelation"])
    slide("HOAPS minus ERA5 und RSS: Sprünge",
          [break_sentence()] + ([step_sentence()] if step_sentence() else []),
          picture="vapour/differences.png")
    if retrieval_rows():
        slide("Retrieval aus SSMIS: Testjahr 2015", [
            "Referenz ist ERA5; verglichen werden dieselben Tage.", rain_sentence()],
              rows=retrieval_rows())
        slide("Retrieval gegen ERA5 im Testjahr", picture="retrieval/test_scatter.png")
    if sensitivity_sentence():
        slide("Strahlungstransport: Empfindlichkeit der Kanäle", [sensitivity_sentence()],
              picture="forward/sensitivity.png")
    if method_rows():
        slide("Modell, Messung und 1D-Var an Inselstationen", onedvar_sentences(),
              rows=method_rows())
    if drift_rows():
        slide("Woher kommt die Drift gegen Radiosonden?", drift_sentences(), rows=drift_rows())
    if cloud_rows():
        slide("Wolkenbedeckung aus CLARA-A3, 1988-2020", [cloud_limit()], rows=cloud_rows())
    slide("Qualitätskontrolle: zwei Verfahren werden gebraucht", [
        "Der Nachbarschaftsvergleich findet Einzelfehler, übersieht aber große Blockfehler.",
        "Die Klimatologie ist bei großen Blockfehlern deutlich besser."], rows=quality_rows())
    sondes = sonde_sentence()
    slide("Anforderungen und Freigabe", [
        f"Entscheidung: {DECISIONS[decision]}", *([sondes] if sondes else [])],
        rows=gcos_rows())
    slide("Klimadienst: Anomalie des letzten Monats", picture="service/anomaly_map.png")
    slide("Grenzen", open_points())
    deck.save(OUT / "Wasserkreislauf_Kurzvortrag.pptx")


def main() -> int:
    decision = load_json("release/decision.json")["decision"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kurzfassung_de.md").write_text(summary_text(decision), encoding="utf-8")
    slides(decision)
    print((OUT / "kurzfassung_de.md").read_text(encoding="utf-8").encode(
        "ascii", "replace").decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
