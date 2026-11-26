"""Compare monthly gridded records of one quantity with each other."""

from __future__ import annotations

import numpy as np
import pandas as pd

from owcc import series


def common_mask(records: dict[str, np.ndarray], share: float = 0.95) -> np.ndarray:
    """Cells with data in at least `share` of the months in every record."""
    mask = None
    for field in records.values():
        present = np.isfinite(field).mean(axis=0) >= share
        mask = present if mask is None else mask & present
    return mask


def regional_series(records: dict[str, np.ndarray], time: pd.DatetimeIndex, lat: np.ndarray,
                    regions: dict[str, np.ndarray], base: tuple[int, int]):
    """Area means of anomalies and of values, using the same cells and months."""
    mask = common_mask(records)
    shared = np.logical_and.reduce([np.isfinite(f) for f in records.values()])
    departures, levels = {}, {}
    for name, field in records.items():
        values = np.where(shared, field, np.nan)
        departure = series.anomalies(values, time, base)
        for region, area in regions.items():
            departures[(region, name)] = series.area_mean(departure, lat, mask & area)
            levels[(region, name)] = series.area_mean(values, lat, mask & area)
    return departures, levels, mask


def tables(departures: dict, levels: dict, time: pd.DatetimeIndex, target: str,
           names: list[str], regions: list[str], periods: dict[str, tuple[int, int]]):
    """Trends per record and, for target minus reference, bias, drift and breaks."""
    years = (time.year + (time.month - 0.5) / 12).to_numpy()
    trends, differences, breaks = [], [], []
    for region in regions:
        for period, (first, last) in periods.items():
            use = (time.year >= first) & (time.year <= last)
            for name in names:
                values = departures[(region, name)][use]
                result = series.trend(values, years[use])
                mean = float(np.nanmean(levels[(region, name)][use]))
                annual = pd.Series(values, index=time[use]).groupby(time[use].year).mean()
                yearly = series.trend(annual.to_numpy(), annual.index.to_numpy(float))
                trends.append({"region": region, "period": period, "record": name,
                               "mean": mean, "percent_per_decade": 100 * result["per_decade"] / mean,
                               **result, "r2_annual": yearly["r2"],
                               "per_decade_annual": yearly["per_decade"]})
        for other in (n for n in names if n != target):
            absolute = levels[(region, target)] - levels[(region, other)]
            gap = departures[(region, target)] - departures[(region, other)]
            keep = np.isfinite(gap)
            drift = series.trend(gap, years)
            differences.append({
                "region": region, "pair": f"{target}-{other}",
                "bias": float(np.nanmean(absolute)),
                "rmsd": float(np.sqrt(np.nanmean(absolute ** 2))),
                "anomaly_std": float(np.std(gap[keep])),
                "correlation": float(np.corrcoef(departures[(region, target)][keep],
                                                 departures[(region, other)][keep])[0, 1]),
                "drift_per_decade": drift["per_decade"], "drift_low": drift["low"],
                "drift_high": drift["high"],
            })
            for found in series.break_points(gap, time):
                breaks.append({"region": region, "pair": f"{target}-{other}", **found})
    return trends, differences, breaks
