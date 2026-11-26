# Independent check in R of the water vapour trends computed in Python.
# Usage (from the project folder): Rscript r/trend_check.R
# Method: ordinary least squares with the sample size reduced by the lag-one
# autocorrelation of the residuals, as in owcc.series.trend.

values <- read.csv("outputs/vapour/monthly_anomalies.csv", check.names = FALSE)
python <- read.csv("outputs/vapour/trends.csv")
python <- python[python$period == "1988-2020", ]

dates <- as.Date(paste0(substr(values$month, 1, 7), "-01"))
years <- as.numeric(format(dates, "%Y")) +
  (as.numeric(format(dates, "%m")) - 0.5) / 12

check <- function(column) {
  y <- values[[column]]
  fit <- lm(y ~ years)
  e <- residuals(fit)
  n <- length(e)
  centred <- e - mean(e)
  r <- max(sum(centred[-1] * centred[-n]) / sum(centred^2), 0)
  effective <- max(n * (1 - r) / (1 + r), 3)
  error <- sqrt(sum(e^2) / (effective - 2) / sum((years - mean(years))^2))
  half <- qt(0.975, effective - 2) * error
  slope <- coef(fit)[[2]]
  parts <- strsplit(column, "__")[[1]]
  data.frame(region = parts[1], record = parts[2], r_per_decade = 10 * slope,
             r_low = 10 * (slope - half), r_high = 10 * (slope + half))
}

result <- do.call(rbind, lapply(setdiff(names(values), "month"), check))
both <- merge(result, python[, c("region", "record", "per_decade", "low", "high")])
both$largest_difference <- pmax(abs(both$r_per_decade - both$per_decade),
                                abs(both$r_low - both$low),
                                abs(both$r_high - both$high))
dir.create("outputs/r", recursive = TRUE, showWarnings = FALSE)
write.csv(both, "outputs/r/trend_check.csv", row.names = FALSE)
print(both, digits = 4)
cat("largest difference between R and Python:", max(both$largest_difference), "\n")
# the input table is rounded to five significant digits
if (max(both$largest_difference) > 1e-3) quit(status = 1)
