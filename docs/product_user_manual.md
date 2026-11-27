# Product user manual

Version 0.2.0. A research study on open data, not a product of CM SAF, EUMETSAT
or DWD. Read the validation report of the same version before using a result.

## What you can use

| File (under `outputs/`) | Content | Unit |
|---|---|---|
| `service/normals_1991_2020.nc` | water vapour normals per calendar month, 1 degree, CF names | kg m-2 |
| `service/indicators.csv` | anomaly, rank, percentile and 12-month mean per region and month | kg m-2 |
| `service/bulletin.md`, `service/anomaly_map.png` | text and map for the latest month | |
| `vapour/monthly_anomalies.csv` | area mean anomalies of the three records | kg m-2 |
| `vapour/trends.csv`, `differences.csv`, `breaks.csv` | trends, drifts, steps | per decade |
| `requirements/matrix.csv` | GCOS ratings with evidence | |
| `radiosondes/summary.csv`, `stations.csv` | comparison with island radiosondes | kg m-2 |
| `retrieval/metrics.csv`, `rain_detection.csv` | retrieval scores against ERA5 | |
| `clouds/summary.csv`, `monthly_anomalies.csv` | cloud fraction over the ocean | % |
| `clouds/reference_trends.csv`, `reference_differences.csv` | CLARA-A3 against ISCCP, 1988-2016 | % |
| `homogeneity/trend_variants.csv` | vapour trends with steps removed (sensitivity) | kg m-2 per decade |
| `drift/stations.csv`, `networks.csv` | analysis of the drift against radiosondes | kg m-2 per decade |
| `onedvar/departures.csv`, `metrics.csv` | simulated against measured temperatures, 1D-Var | K, kg m-2 |
| `onedvar/differences.csv`, `coverage.csv` | interval of the method differences, check of the stated uncertainty | kg m-2, share |
| `extremes/largest_precipitation.csv` | the largest rain values with their support | mm per day |
| `briefing/` | German summary and slides | |
| `users/traceability.csv` | user requirements and their state | |
| `release/validation_report.md`, `checklist.csv` | checks and release decision | |

## Variables of the gridded file

`water_vapour_normal(month, lat, lon)`: mean total column water vapour of the
calendar month over 1991-2020. `lat` and `lon` are cell centres. Missing values
mark land, sea ice and cells with fewer than 20 valid years.

## Access

```bash
uvicorn owcc.app:app
curl "http://127.0.0.1:8000/indicators/tropics_20?month=2020-12"
```

`/regions` lists the regions, `/bulletin` returns the text, `/docs` describes the
interface.

## Regions

| Name | Area |
|---|---|
| `global_70` | 70 south to 70 north |
| `tropics_20` | 20 south to 20 north |
| `north_atlantic` | 40-70 north, 70 west to 0 |
| `north_pacific` | 40-70 north, 140 east to 120 west |

The longitude limits of the two sectors are choices of this study.

## Fitness for purpose

| Use | Advice |
|---|---|
| Describing how unusual a month is | suitable, with the rank and the number of years |
| Large-scale water vapour trends | suitable together with the second record and the step list |
| Trends over small areas | check steps and differences for the area first |
| Daily or sub-daily questions | not suitable: monthly means |
| Land or sea ice | no data |
| Operational warnings or legal use | not suitable |

## Known issues

- Significant steps against the reference records exist; several lie next to
  changes of satellites (see the step list). They are reported, not corrected.
- The HOAPS vapour record changes from the thematic to the interim record in 2015.
- Precipitation and flux records end in 2014.

## How to cite the inputs

Cite each data set as its provider asks; `data/manifest.json` lists the sources.
HOAPS 4.0: https://doi.org/10.5676/EUM_SAF_CM/HOAPS/V002.

## Feedback

Needs, errors and wishes are collected as described in
`docs/user_requirements.md` and answered in the notes of the next version.
