# Changes

## 0.2.0

- Comparison with the ERA5 precipitation, evaporation and latent heat flux joined.
- Correction in the radiative transfer simulation: the sky radiation reflected by
  the sea was missing. The channel sensitivities of version 0.1.0 were too small.
- New: simulated against measured brightness temperatures and a simplified 1D-Var
  at island radiosonde stations (`owcc.onedvar`).
- New: analysis of the drift against radiosondes (`owcc.drift`), trend
  sensitivity to steps (`owcc.homogeneity`) and a check of the largest rain values
  (`owcc.extremes`).
- New: ISCCP H as a second cloud record (`owcc.isccp`, `owcc.clouds`).
- Validation report, German summary and slides cover the new results.
- A [short account of the results](docs/short_note.md).

## 0.1.0

- First processing and validation chain from download to release decision.
