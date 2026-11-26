"""Leading patterns of variability and a bootstrap check of the trend intervals.

EOF: area-weighted singular value decomposition of the water vapour anomalies
after removing the linear trend of every cell, for HOAPS and ERA5 on the same
cells. Bootstrap: moving blocks of the trend residuals are resampled, which
gives a second trend interval that does not rely on the first-order model.

Usage: python -m owcc.diagnostics  (after owcc.vapour)
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from owcc import grid, series, vapour
from owcc.download import ROOT

OUT = ROOT / "outputs" / "diagnostics"
BLOCKS = (12, 24, 48)


def detrend(matrix: np.ndarray) -> np.ndarray:
    """Remove the straight line fitted to every column of (time, cell)."""
    x = np.arange(matrix.shape[0], dtype=float)
    x -= x.mean()
    centred = matrix - matrix.mean(axis=0)
    return centred - np.outer(x, x @ centred / (x @ x))


def eof(matrix: np.ndarray, weights: np.ndarray, modes: int = 3):
    """Patterns (mode, cell), components (time, mode) and explained shares."""
    left, singular, right = np.linalg.svd(matrix * weights, full_matrices=False)
    share = singular ** 2 / np.sum(singular ** 2)
    scale = singular[:modes] / np.sqrt(matrix.shape[0])
    patterns = right[:modes] * scale[:, None] / weights
    components = left[:, :modes] * np.sqrt(matrix.shape[0])
    for k in range(modes):  # fix the arbitrary sign: positive mean pattern
        if patterns[k].mean() < 0:
            patterns[k] *= -1
            components[:, k] *= -1
    return patterns, components, share[:modes]


def bootstrap_trend(values: np.ndarray, years: np.ndarray, block: int,
                    draws: int = 2000, seed: int = 1) -> tuple[float, float]:
    """95 % interval of the trend per decade from a moving block bootstrap."""
    slope, intercept = np.polyfit(years, values, 1)
    fitted = slope * years + intercept
    residual = values - fitted
    n = values.size
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, (draws, int(np.ceil(n / block))))
    index = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    samples = fitted + residual[index]
    x = years - years.mean()
    slopes = samples @ x / (x @ x)
    low, high = np.percentile(slopes, [2.5, 97.5])
    return float(10 * low), float(10 * high)


def main() -> int:
    cube = vapour.build_cube()
    time = pd.DatetimeIndex(cube["time"].values)
    years = (time.year + (time.month - 0.5) / 12).to_numpy()
    mask = np.ones((grid.LAT.size, grid.LON.size), dtype=bool)
    for name in ("hoaps", "era5"):
        mask &= np.isfinite(cube[name].values).all(axis=0)
    mask &= grid.box((-60, 60))
    weights = np.sqrt(np.cos(np.deg2rad(grid.LAT)))[:, None].repeat(grid.LON.size, 1)[mask]
    results, components, patterns = [], {}, {}
    for name in ("hoaps", "era5"):
        departure = series.anomalies(cube[name].values, time)[:, mask].astype(np.float64)
        patterns[name], components[name], share = eof(detrend(departure), weights)
        results += [{"record": name, "mode": k + 1, "explained_share": float(s)}
                    for k, s in enumerate(share)]
    for row in results:
        k = row["mode"] - 1
        row["component_correlation_hoaps_era5"] = float(abs(np.corrcoef(
            components["hoaps"][:, k], components["era5"][:, k])[0, 1]))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUT / "eof.csv", index=False, float_format="%.5g")
    pd.DataFrame(components["hoaps"], index=time, columns=["pc1", "pc2", "pc3"]).to_csv(
        OUT / "components_hoaps.csv", index_label="month", float_format="%.5g")
    figure, axes = plt.subplots(2, 1, figsize=(9, 7))
    for axis, name in zip(axes, ("hoaps", "era5")):
        field = np.full(mask.shape, np.nan)
        field[mask] = patterns[name][0]
        limit = np.nanpercentile(np.abs(field), 98)
        image = axis.imshow(field, origin="lower", extent=(-180, 180, -90, 90), cmap="RdBu_r",
                            vmin=-limit, vmax=limit)
        axis.set_title(f"{vapour.LABELS[name]}: first pattern of detrended anomalies (kg m$^{{-2}}$)",
                       fontsize=9)
        axis.set_ylim(-65, 65)
        figure.colorbar(image, ax=axis, shrink=0.85)
    figure.tight_layout()
    figure.savefig(OUT / "eof1.png", dpi=130)
    plt.close(figure)

    monthly = pd.read_csv(ROOT / "outputs" / "vapour" / "monthly_anomalies.csv")
    intervals = []
    for column in monthly.columns[1:]:
        region, name = column.split("__")
        values = monthly[column].to_numpy()
        model = series.trend(values, years)
        row = {"region": region, "record": name, "per_decade": model["per_decade"],
               "model_low": model["low"], "model_high": model["high"]}
        for block in BLOCKS:
            row[f"block{block}_low"], row[f"block{block}_high"] = bootstrap_trend(
                values, years, block)
        intervals.append(row)
    pd.DataFrame(intervals).to_csv(OUT / "trend_intervals.csv", index=False, float_format="%.5g")
    print(pd.DataFrame(results).to_string(index=False))
    print(pd.DataFrame(intervals).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
