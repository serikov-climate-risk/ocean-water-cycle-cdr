# Water vapour and precipitation over the ocean: from user requirements to release

An automated processing and validation chain for satellite climate data records
over the global ocean, built on open data.

**Question.** Can the trends of water vapour and precipitation in the HOAPS 4.0
satellite record be trusted, does the record meet the GCOS requirements, and how
can it be extended, checked and released automatically?

This is an independent research study. It is not a product of CM SAF, EUMETSAT,
DWD or any other data provider.

Status: version 0.2.0. All stages run on the open inputs listed below. A short
account of the results is in [docs/short_note.md](docs/short_note.md).

## What the chain does

| Stage | Module | Content |
|---|---|---|
| Download | `owcc.fetch` | resumable, parallel, checksums, one running instance |
| Water vapour | `owcc.vapour` | HOAPS against ERA5 and the RSS merged record: trends, drift, steps |
| Satellite changes | `owcc.satellites` | steps in the record against the satellites in use |
| Fluxes | `owcc.fluxes` | precipitation, evaporation, latent heat flux, wind |
| Quality control | `owcc.quality` | four detectors, tested with inserted errors |
| Clouds | `owcc.clouds` | CLARA-A3 cloud fraction: trends, steps, link to vapour and rain, comparison with ISCCP |
| Radiosondes | `owcc.radiosondes` | island stations, triple collocation |
| Radiative transfer | `owcc.forward` | sensitivity of the imager channels to water vapour (PyRTlib) |
| Retrieval | `owcc.retrieval` | vapour, wind, cloud water and rain from brightness temperatures |
| Variational retrieval | `owcc.onedvar`, `owcc.verification` | measured against simulated temperatures, simplified 1D-Var at island stations |
| Drift and steps | `owcc.drift`, `owcc.homogeneity` | cause of the radiosonde drift, trend sensitivity |
| Extremes | `owcc.extremes` | the largest rain values one by one |
| Requirements | `owcc.requirements`, `owcc.users` | GCOS-245 ratings, user requirements and their trace |
| Climate service | `owcc.service`, `owcc.app` | normals 1991-2020, indicators, bulletin, web service |
| Diagnostics | `owcc.diagnostics`, `owcc.sections` | patterns of variability, bootstrap, latitude sections |
| Release | `owcc.release` | checklist, decision and validation report |
| Briefing | `owcc.briefing` | German summary and slides filled from the result tables |

## Run

```bash
pip install -e ".[test,app]"
python -m owcc.fetch      # download the inputs, resumes after interruptions
python -m owcc.isccp      # second cloud record (about 1.5 GB read, resumes)
python -m owcc.run        # rebuild every result whose inputs or code changed
python -m pytest
uvicorn owcc.app:app      # web service on the indicators
Rscript r/trend_check.R   # independent check of the trends in R
python -m owcc.kernels    # speed comparison: NumPy, Dask, C++, Fortran (Linux)
```

The Climate Data Store requests need a free account, its key in `~/.cdsapirc`
and the accepted licences. The four HOAPS flux archives are ordered by hand at
https://wui.cmsaf.eu and read with `python -m owcc.ingest FOLDER`.

## Data

| Data | Source |
|---|---|
| HOAPS 4.0 water vapour, 1988-2020 | Copernicus Climate Data Store |
| HOAPS 4.0 precipitation, evaporation, latent heat flux, wind, 1988-2014 | CM SAF, https://doi.org/10.5676/EUM_SAF_CM/HOAPS/V002 |
| ERA5 reanalysis | Climate Data Store and the ARCO-ERA5 store |
| SSMIS brightness temperatures (CSU fundamental climate data record) | NOAA NCEI |
| Radiosondes (IGRA 2) | NOAA NCEI |
| Merged water vapour record | Remote Sensing Systems |
| Monthly precipitation (GPCP) | NOAA PSL |
| Cloud fraction (CLARA-A3) | Climate Data Store |
| Cloud amount (ISCCP H, monthly) | NOAA NCEI |
| Radiosonde station history (IGRA 2) | NOAA NCEI |

The data keep the licences of their providers and are not part of this
repository. `data/manifest.json` records source, size and checksum of every
input.

## Limits

- ERA5 assimilates satellite and radiosonde data, and the two satellite records
  share their instruments: no comparison here is fully independent.
- The retrieval is trained and tested against ERA5; for rain and cloud water this
  measures agreement with a model, not accuracy.
- The user profiles are assumptions. No user has been asked.
- The 1D-Var is a small demonstration of the method used by HOAPS, not that
  retrieval: five channels of one sensor, a flat sea with a fitted wind term, no
  scattering.
- The Docker image and the SLURM script have not been run on a cluster or a
  container host by hand; the container is checked only in continuous integration.
