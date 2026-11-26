"""Area means, anomalies, trends and break detection for monthly records."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def area_mean(field: np.ndarray, lat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cosine-weighted mean of (time, lat, lon) over the masked, valid cells."""
    weights = np.cos(np.deg2rad(lat))[None, :, None] * mask[None, :, :]
    weights = np.broadcast_to(weights, field.shape)
    valid = np.isfinite(field) & (weights > 0)
    total = np.where(valid, weights, 0.0).sum(axis=(1, 2))
    summed = np.where(valid, field * weights, 0.0).sum(axis=(1, 2))
    return np.where(total > 0, summed / np.where(total > 0, total, 1.0), np.nan)


def anomalies(field: np.ndarray, time: pd.DatetimeIndex,
              base: tuple[int, int] = (1991, 2020)) -> np.ndarray:
    """Departure of every value from the base-period mean of its calendar month."""
    result = np.full(field.shape, np.nan, dtype=np.float32)
    in_base = (time.year >= base[0]) & (time.year <= base[1])
    for month in range(1, 13):
        select = time.month == month
        reference = field[select & in_base]
        count = np.isfinite(reference).sum(axis=0)
        total = np.where(np.isfinite(reference), reference, 0.0).sum(axis=0)
        normal = np.where(count > 0, total / np.maximum(count, 1), np.nan)
        result[select] = field[select] - normal
    return result


def lag_one(values: np.ndarray) -> float:
    centred = values - values.mean()
    denominator = float(np.dot(centred, centred))
    return float(np.dot(centred[1:], centred[:-1]) / denominator) if denominator else 0.0


def trend(values: np.ndarray, years: np.ndarray) -> dict:
    """Linear trend per decade with a 95 % interval allowing for autocorrelation.

    The number of independent values is reduced to n (1 - r) / (1 + r), where r
    is the lag-one autocorrelation of the residuals.
    """
    keep = np.isfinite(values)
    x, y = years[keep], values[keep]
    n = y.size
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    r = max(lag_one(residual), 0.0)
    effective = max(n * (1 - r) / (1 + r), 3.0)
    spread = float(np.sum((x - x.mean()) ** 2))
    error = np.sqrt(np.sum(residual ** 2) / (effective - 2) / spread)
    half = stats.t.ppf(0.975, effective - 2) * error
    total = float(np.sum((y - y.mean()) ** 2))
    return {
        "per_decade": float(10 * slope), "low": float(10 * (slope - half)),
        "high": float(10 * (slope + half)), "r2": float(1 - np.sum(residual ** 2) / total),
        "lag_one": float(r), "n": int(n), "n_effective": float(effective),
    }


def _snht(values: np.ndarray, margin: int) -> tuple[np.ndarray, int]:
    z = (values - values.mean(axis=-1, keepdims=True)) / values.std(axis=-1, keepdims=True)
    n = z.shape[-1]
    k = np.arange(margin, n - margin)
    head = np.cumsum(z, axis=-1)[..., k - 1]
    tail = z.sum(axis=-1, keepdims=True) - head
    statistic = head ** 2 / k + tail ** 2 / (n - k)
    return statistic, margin


def break_point(values: np.ndarray, time: pd.DatetimeIndex, margin: int = 12,
                draws: int = 2000, seed: int = 1) -> dict:
    """Standard normal homogeneity test for one step in a difference series.

    The p value comes from autocorrelated random series (first-order model with
    the lag-one value of the series after removing the fitted step), because the
    textbook critical values assume independent months.
    """
    keep = np.isfinite(values)
    y, t = values[keep], time[keep]
    statistic, offset = _snht(y, margin)
    best = int(np.argmax(statistic))
    split = best + offset
    step = float(y[split:].mean() - y[:split].mean())
    residual = np.concatenate([y[:split] - y[:split].mean(), y[split:] - y[split:].mean()])
    r = float(np.clip(lag_one(residual), 0.0, 0.98))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((draws, y.size + 100))
    for i in range(1, noise.shape[1]):
        noise[:, i] += r * noise[:, i - 1]
    simulated = _snht(noise[:, 100:], margin)[0].max(axis=1)
    p = (1 + np.sum(simulated >= statistic[best])) / (1 + draws)
    return {
        "first_month_after": t[split].strftime("%Y-%m"), "step": step,
        "statistic": float(statistic[best]), "p": float(p), "lag_one": r,
    }


def break_points(values: np.ndarray, time: pd.DatetimeIndex, level: float = 0.01,
                 minimum: int = 36, limit: int = 4, **options) -> list[dict]:
    """Several steps by splitting the series again at every significant break.

    The level applies to each single test, so the chance of at least one false
    break rises with the number of tests.
    """
    keep = np.isfinite(values)
    segments, found = [(values[keep], time[keep])], []
    while len(found) < limit:
        tested = [(break_point(y, t, **options), index)
                  for index, (y, t) in enumerate(segments) if y.size >= minimum]
        tested = [item for item in tested if item[0]["p"] <= level]
        if not tested:
            break
        result, index = max(tested, key=lambda item: item[0]["statistic"])
        found.append(result)
        y, t = segments.pop(index)
        split = int(np.sum(t < pd.Timestamp(result["first_month_after"] + "-01")))
        segments += [(y[:split], t[:split]), (y[split:], t[split:])]
    return sorted(found, key=lambda item: item["first_month_after"])
