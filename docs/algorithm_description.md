# Algorithm theoretical basis

Version 0.2.0. Describes what the code does; results are in the validation report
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

Non-scattering simulation with PyRTlib (absorption model R19SD) over a flat sea;
sea water permittivity after Klein and Swift (1977), developed for low
frequencies. From the satellite the library adds the surface emission to the
atmosphere but not the sky radiation reflected by the surface, so the code
computes the downward sky radiation in a second run and adds it, weighted by one
minus the emissivity and by the transmission of the path. A test with an
isothermal atmosphere checks both limits of the emissivity. Used here for the
sensitivity of the channels to water vapour in standard atmospheres. No wind
roughness, no rain.

## 6a. Simulated against measured temperatures and 1D-Var (`onedvar`)

**Matchups.** F16 channels 19V, 19H, 22V, 37V and 37H, mean of the ocean pixels
0.5 to 2.5 degrees from an island station within three hours of the launch, at
least 20 pixels with 37V minus 37H of 40 K or more (screens rain and thick
cloud). Radiosonde profiles on fixed levels; humidity must reach 7 km and
temperature 12 km, a standard atmosphere is used above.

**Forward model.** Section 6 with one liquid cloud layer from 1 to 2 km and the
monthly ERA5 sea surface temperature. Measured minus simulated is fitted on 2008
as offset plus a slope times the ERA5 wind speed per channel (second fit without
cases further than three robust standard deviations). The covariance of the
remaining differences is the observation error, which therefore includes the
mismatch in space and time.

**State and background.** Two factors on the relative humidity (below and above
2 km), wind speed and cloud liquid water. Background: mean profile of the
station and calendar month in 2000-2007; temperature is taken from it and not
retrieved. Background error variances from the 2008 soundings and ERA5.

**Solution.** Gauss-Newton iteration with finite difference derivatives, at most
six steps, state kept within physical bounds. A case is accepted when it
converged and the squared normalised residual is at most twice the number of
channels. The stated uncertainty of the vapour column follows from the posterior
covariance.

**Verification.** 2009 and 2015, against the vapour column of the same sounding;
for comparison the background, the regression of section 5 without 91 GHz and
ERA5. Nothing is tuned on these years. The interval of a difference in root mean
square error comes from drawing whole stations with replacement, and the stated
uncertainty is checked against the share of errors within one and two standard
deviations (`verification`).

**Limits.** Not the HOAPS retrieval: HOAPS uses RTTOV, more channels, a rough sea
model and an NWP background. One sensor, island locations only, a point sounding
against an area of pixels, ERA5 wind and cloud water in the fit.

## 7. Radiosonde comparison (`radiosondes`)

Island and coastal IGRA 2 stations with long records. Precipitable water from the
surface to 500 hPa, monthly means with at least 15 soundings, compared with the
mean of the valid cells within 1.5 degrees. The missing layer above 500 hPa
makes the absolute difference a lower-biased reference; anomalies and drifts are
the main measures. Triple collocation assumes independent errors, which ERA5 and
the radiosondes do not fulfil.

## 7a. Cause of the drift against radiosondes (`drift`)

Per station: drift of HOAPS, ERA5 and RSS minus sonde on the same months; the
difference RSS minus sonde (RSS uses no radiosondes) fitted with a step at every
change documented in the IGRA station history (sonde type, humidity sensor or
algorithm, radiation correction, data cut-off, computer, ground equipment,
station move), compared with 500 fits with the same number of steps at random
months; share of daytime launches and launches per month, early against late
years. With several steps in a short record the drift and the steps cannot be
separated well, so the fitted drifts of single stations are not corrections.

## 7b. Sensitivity of the trends to steps (`homogeneity`)

The vapour trends are recomputed with the steps of HOAPS minus ERA5, or minus
RSS, removed (added to the earlier months), and from the first large step on. A
step in a difference may belong to either record: this is a sensitivity test.

## 8. Clouds (`clouds`, `isccp`)

CLARA-A3 monthly cloud fraction (0.25 degree) averaged to 1 degree cells with at
least half of the pixels, ocean cells of the vapour record. Trends and steps of
the detrended area means as above; correlation of monthly anomalies with water
vapour and precipitation; the uncertainty stated by the product is reported.
Second record: ISCCP H monthly cloud amount (1 degree, 1988-2016), compared on
the same cells and months. ISCCP uses AVHRR as well as geostationary imagers, so
agreement does not exclude shared errors.

## 8a. Largest precipitation values (`extremes`)

The 20 largest monthly cell values with the number of observations, the
surrounding cells, the usual value of the cell, ERA5 and GPCP, and a screening
label.

## 9. Requirements and release (`requirements`, `release`)

GCOS-245 values are stored with their page numbers. Uncertainty is judged by
twice the cell root mean square difference from a reference (30-60 degrees),
stability by the interval of the drift. A release is held when a check fails or
has not run.
