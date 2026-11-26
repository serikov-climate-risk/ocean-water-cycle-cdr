# Algorithm theoretical basis

Version 0.1.0. Describes what the code does; results are in the validation report
(`outputs/release/validation_report.md`, built by `python -m owcc.run`).

## 1. Common grid and area means (`grid`, `compare`)

- Target grid: global 1 degree cells.
- HOAPS (0.5 degree cells): mean of 2 x 2 cells, at least two of them valid.
- ERA5 on a point grid: weights 1/4, 1/2, 1/4 (0.5 degree) in each direction.
- Comparisons use only cells with data in at least 95 % of the months in every
  record, and in each month only cells valid in all records.
- Anomaly: value minus the 1991-2020 mean of the calendar month in the same cell
  (1991-2014 for the flux records). Area means are weighted by cos(latitude).

## 2. Trends (`series.trend`)

Ordinary least squares on monthly anomalies. The number of independent values is
n (1 - r) / (1 + r), with r the lag-one autocorrelation of the residuals, and
the 95 % interval uses Student's t with that number. A moving block bootstrap
(`diagnostics`, blocks of 12, 24 and 48 months) gives a second interval.

## 3. Steps in a record (`series.break_point`, `satellites`)

Standard normal homogeneity test on the difference of two records. Because the
months are not independent, the p value comes from random first-order
autoregressive series with the same lag-one value. Further steps are sought by
splitting the series at each significant step (1 % per test, at most four).
Steps are listed next to changes of the satellite set taken from the satellite
bit mask of the product. Limits: the level applies to each test, not to all of
them together; the reference records have steps of their own.

## 4. Quality control (`quality`)

Suspicion scores per ocean cell: distance from the median of the same cell and
calendar month (in robust standard deviations), distance from the median of the
eight neighbours, an isolation forest on both distances, observation count and
scatter. Detectors are compared by inserting errors of 3, 5 and 8 robust
standard deviations into single cells and into 7 x 7 blocks and flagging 1 % of
the cells. The test says nothing about error types that were not inserted.

## 5. Retrieval from brightness temperatures (`arco`, `retrieval`)

**Inputs.** SSMIS F16, gridded fundamental climate data record, 0.25 degree:
19.35 V/H, 22.235 V, 37 V/H, 91.665 V/H GHz and the Earth incidence angle.

**Reference.** ERA5 total column water vapour, 10 m wind speed, cloud liquid
water and hourly precipitation from the ARCO-ERA5 store, averaged to 1 degree.

**Collocation.** Pixels of one orbit direction inside half an hour of the ERA5
time (for rain: inside the hour over which ERA5 accumulates) are averaged to
1 degree cells with at least 8 of 16 pixels. Only cells with a HOAPS monthly
value are kept, which removes land and sea ice. Sample: the 5th of every month;
four times per day, with the start hour moving from day to day so that all
longitudes are met.

**Split by year.** 2008 training, 2009 choice of the model and of the rain
threshold, 2015 independent test. No random split inside a year, which would let
neighbouring pixels appear on both sides.

**Models.** Training mean (reference), linear regression, ridge regression with
log(295 K - T) terms, gradient boosting, neural network with two layers of 64
units. The model with the smallest validation error is reported for the test
year. An 80 % interval comes from quantile boosting and is widened by the margin
that gives 80 % coverage in 2009 (conformalised quantile regression); coverage
in 2015 is reported before and after. Rain: detection by logistic regression and boosting (threshold with the
largest critical success index in 2009), rate by boosting on the logarithm for
raining cells.

**Channel failure.** In the sample the 91 GHz channels of F16 are missing from
May to August 2015. A second set of models without them is fitted on the same
training data and covers those days.

**Limits.** ERA5 is a model and has assimilated microwave radiances: the scores
measure agreement with it. Rain and cloud water of ERA5 are weak references.
One sensor; no transfer to SSM/I or to other satellites is shown. No correction
for the incidence angle or for diurnal sampling beyond the angle as input.

## 6. Radiative transfer (`forward`)

Clear-sky, non-scattering simulation with PyRTlib for standard atmospheres with
scaled water vapour over a flat sea; sea water permittivity after Klein and
Swift (1977), developed for low frequencies. Used for the sensitivity of the
channels, not for absolute calibration. No wind roughness, no rain.

## 7. Radiosonde comparison (`radiosondes`)

Island and coastal IGRA 2 stations with long records. Precipitable water from the
surface to 500 hPa, monthly means with at least 15 soundings, compared with the
mean of the valid cells within 1.5 degrees. The missing layer above 500 hPa
makes the absolute difference a lower-biased reference; anomalies and drifts are
the main measures. Triple collocation assumes independent errors, which ERA5 and
the radiosondes do not fulfil.

## 8. Clouds (`clouds`)

CLARA-A3 monthly cloud fraction (0.25 degree) averaged to 1 degree cells with at
least half of the pixels, ocean cells of the vapour record. Trends and steps of
the detrended area means as above; correlation of monthly anomalies with water
vapour and precipitation; the uncertainty stated by the product is reported. No
independent cloud reference is used, so instrument and orbit effects in the
trend are not separated.

## 9. Requirements and release (`requirements`, `release`)

GCOS-245 values are stored with their page numbers. Uncertainty is judged by
twice the cell root mean square difference from a reference (30-60 degrees),
stability by the interval of the drift. A release is held when a check fails or
has not run.
