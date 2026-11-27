# How far can the water vapour and precipitation trends of HOAPS 4.0 be trusted?

Short account of the results, version 0.2.0. Independent research study on open
data, not a product of CM SAF, EUMETSAT or DWD. Methods are described in the
[algorithm description](algorithm_description.md); every number below is read
from the tables that `python -m owcc.run` writes to `outputs/`.

## 1. Question and data

HOAPS 4.0 is a satellite climate data record of water vapour, precipitation,
evaporation and related quantities over the ice-free ocean. It is compared here
with the ERA5 reanalysis, the merged water vapour record of Remote Sensing
Systems (RSS), the GPCP precipitation analysis and island radiosondes (IGRA 2).
None of these is an independent truth: ERA5 assimilates satellite and radiosonde
data and the two satellite records use the same instruments.

Trends are least squares fits to monthly anomalies of area means on common cells
and months, with 95 % intervals that allow for the autocorrelation.

## 2. Water vapour trends, 1988-2020

| kg m-2 per decade | HOAPS | ERA5 | RSS |
|---|---|---|---|
| ocean, 70 S to 70 N | 0.47 (0.36 to 0.57) | 0.39 (0.28 to 0.51) | 0.43 (0.32 to 0.54) |
| tropics, 20 S to 20 N | 0.70 (0.49 to 0.91) | 0.53 (0.32 to 0.74) | 0.64 (0.41 to 0.87) |

All three records show moistening. HOAPS has the largest trend in both regions.
Against the GCOS stability values the global drift of HOAPS reaches the
breakthrough level against ERA5 (0.07) and the goal level, the strictest one,
against RSS (0.04); the rating uses the whole 95 % interval of the drift.

## 3. A step in 1992

The global difference HOAPS minus ERA5 has a step of 0.41 kg m-2 starting in
February 1992, one month after satellite F11 replaced F08 in the record. The
trend depends on how this step is treated:

| HOAPS trend, kg m-2 per decade | global | tropics |
|---|---|---|
| as released | 0.47 | 0.70 |
| steps against ERA5 removed | 0.39 | 0.55 |
| steps against RSS removed | 0.43 | 0.66 |
| from February 1992 on | 0.52 | 0.72 |
| ERA5 from February 1992 on | 0.53 | 0.70 |
| RSS from February 1992 on | 0.43 | 0.62 |

From February 1992 on HOAPS and ERA5 give nearly the same trends, while RSS
stays lower. A step in a difference may belong to either record, and the timing
next to a satellite change does not prove its cause. The variants are a
sensitivity test, not a correction.

## 4. Radiosondes

At 28 island stations (water vapour from the surface to 500 hPa) the median
anomaly correlation is 0.83 for HOAPS, 0.83 for RSS and 0.87 for ERA5. All three
records drift against the sondes: the median drift is 0.25 (HOAPS), 0.20 (ERA5)
and 0.20 (RSS) kg m-2 per decade.

- The station drifts are almost the same for the three records (correlation 0.99
  between HOAPS and ERA5 and above 0.99 between HOAPS and RSS).
- The drifts differ between station networks, here four groups with 20 of the
  stations:

| median drift against sondes | stations | HOAPS | ERA5 | RSS |
|---|---|---|---|---|
| US Pacific islands | 7 | +1.29 | +0.90 | +1.21 |
| French stations in the Pacific | 4 | -0.68 | -0.68 | -0.78 |
| Japan | 3 | +0.10 | +0.02 | +0.07 |
| Australia and New Zealand | 6 | +0.32 | +0.22 | +0.24 |

- Changes documented in the station history do not explain the drift. Of 18
  stations with documented changes, only at one do steps at the documented dates
  fit better than 95 % of sets of random dates.

A drift shared by three records with different construction points to the station
series, or to the difference between a point and an area, rather than to one
record. Which of the two it is remains open.

## 5. Precipitation and surface fluxes, 1988-2014

| trend per decade, 70 S to 70 N | HOAPS | ERA5 |
|---|---|---|
| precipitation, mm per day | 0.000 (-0.044 to 0.044) | 0.093 (0.075 to 0.110) |
| evaporation, mm per day | 0.113 (0.076 to 0.149) | 0.126 (0.112 to 0.141) |
| wind speed, m s-1 | 0.089 (0.057 to 0.121) | 0.064 (0.045 to 0.083) |

HOAPS shows no precipitation trend where ERA5 shows an increase. On the coarser
grid of GPCP neither HOAPS (-0.001) nor GPCP (0.003) has a significant trend.
The precipitation stability requirement is therefore not met against ERA5 and
inconclusive against GPCP.

The 20 largest monthly rain values were checked one by one. For 16 of them ERA5
or GPCP also show high values; for the other four only the surrounding HOAPS
cells do. Fifteen belong to March 1997 in the Coral Sea, the month of
[Tropical Cyclone Justin](https://www.bom.gov.au/cyclone/history/justin.shtml).
These are screening rules, not proof that a value is right.

## 6. Automated quality control

Errors of known size were inserted into the monthly fields and 1 % of the cells
flagged. For single cells and an error of five robust standard deviations the
comparison with the neighbouring cells finds all inserted water vapour errors and
80 % of the precipitation errors. For 7 x 7 blocks of the same size in
precipitation the best detector finds 15 %. Spatially coherent errors need
another check.

## 7. Retrieval from brightness temperatures

Statistical retrievals for SSMIS F16 were trained on 2008, chosen on 2009 and
tested on 2015 against ERA5. The neural network reaches a root mean square
difference of 1.39 kg m-2 for water vapour (linear regression 2.68) and 1.52 m s-1
for wind speed. The calibrated 80 % interval for water vapour covers 80 % of the
test values. These numbers measure agreement with a model, not accuracy.

## 8. Radiative transfer and a simplified 1D-Var

In standard atmospheres the horizontally polarised 91 GHz channel responds most
strongly to water vapour (1.9 to 2.7 K per kg m-2, non-scattering simulation over
a flat sea).

Measured brightness temperatures of SSMIS F16 were then compared with simulations
for 327 radiosonde launches at 20 island stations. In its satellite mode the
radiative transfer library leaves out the sky radiation reflected by the sea; it
is added here. On the 2008 cases the mean difference, measured minus simulated,
is within 1.4 K for 19V, 22V and 37V but 8.3 K for 19H and 9.5 K for 37H, where
it grows with wind speed (0.9 and 1.1 K per m s-1), as expected for a model
without sea roughness. A correction linear in wind speed was fitted on 2008.

A 1D-Var with four state variables (humidity below and above 2 km, wind speed and
cloud water) starts from the station climatology of 2000-2007. Verification
against the sondes of 2009 and 2015, which were not used for fitting:

| water vapour, kg m-2, 202 cases | bias | RMSE | correlation |
|---|---|---|---|
| background (climatology) | -1.2 | 7.7 | 0.92 |
| simplified 1D-Var | -0.8 | 4.7 | 0.97 |
| regression trained on ERA5 | -1.7 | 5.1 | 0.97 |
| ERA5 | -1.5 | 4.7 | 0.97 |

- Resampling whole stations, the RMSE of the 1D-Var is lower than that of the
  regression by 0.40 (95 % interval 0.12 to 0.66) and cannot be told apart from
  ERA5 (difference 0.02, interval -0.55 to 0.57).
- The uncertainty stated by the 1D-Var is too small: 49 % of the errors lie within
  one stated standard deviation and 81 % within two.
- The comparison is not fully independent: ERA5 assimilates radiosondes, and the
  forward model correction uses ERA5 wind and cloud water.

This is a small demonstration of the method used by HOAPS, not that retrieval.

## 9. Clouds

CLARA-A3 cloud fraction over the ocean is compared with ISCCP H on the same cells
and months. ISCCP also uses the AVHRR imagers on the polar orbits, so it is a
second record and not an independent truth.

| cloud fraction trend 1988-2016, percentage points per decade | CLARA-A3 | ISCCP H | drift of CLARA minus ISCCP |
|---|---|---|---|
| ocean, 70 S to 70 N | -1.33 (-1.69 to -0.98) | -1.51 (-1.80 to -1.22) | 0.18 (-0.42 to 0.78) |
| tropics | -1.12 (-1.51 to -0.74) | -2.13 (-2.63 to -1.63) | 1.01 (0.12 to 1.89) |
| North Atlantic, 40 to 70 N | -1.30 (-1.73 to -0.87) | -0.84 (-1.09 to -0.59) | -0.46 (-0.75 to -0.16) |
| North Pacific, 40 to 70 N | -1.72 (-2.12 to -1.32) | -0.45 (-0.71 to -0.20) | -1.27 (-1.67 to -0.86) |

Both records show less cloud in all four regions, and globally their trends agree
within the intervals (correlation of the monthly anomalies 0.74). In the three
smaller regions the difference between them drifts, and it has steps there too
(tropics 1992, North Atlantic 2001 and 2006, North Pacific 2002). The size of the
regional cloud trends is therefore not established.

## 10. Release decision and limits

The automated checklist gives "release with documented limitations": inputs are
traceable, the vapour record is complete and meets the stability requirement, and
the steps against the references are reported as a warning.

Limits of this account: no independent truth over the open ocean; island stations
only; monthly means; the requirement values are those of GCOS-245 as entered in
`config/gcos_requirements.csv`; the user profiles are assumptions and no user has
been asked.
