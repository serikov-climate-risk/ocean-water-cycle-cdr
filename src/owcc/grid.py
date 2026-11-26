"""Bring the water vapour records to one global 1 degree grid.

Target: cell centres -89.5 ... 89.5 north and -179.5 ... 179.5 east.
"""

from __future__ import annotations

import numpy as np

LAT = np.arange(-89.5, 90.0, 1.0)
LON = np.arange(-179.5, 180.0, 1.0)


def coarsen_half_degree(field: np.ndarray, minimum: int = 2) -> np.ndarray:
    """Average 2 x 2 blocks of (time, lat, lon); need `minimum` valid cells."""
    t, ny, nx = field.shape
    blocks = field.reshape(t, ny // 2, 2, nx // 2, 2)
    valid = np.isfinite(blocks)
    count = valid.sum(axis=(2, 4))
    total = np.where(valid, blocks, 0.0).sum(axis=(2, 4))
    return np.where(count >= minimum, total / np.maximum(count, 1), np.nan).astype(np.float32)


def hoaps_to_grid(field: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """HOAPS 0.5 degree cells (80 S to 80 N) on the 1 degree grid."""
    if lat[0] > lat[-1]:
        field, lat = field[:, ::-1, :], lat[::-1]
    coarse = coarsen_half_degree(field)
    centres = 0.5 * (lat[0::2] + lat[1::2])
    first = int(round(centres[0] - LAT[0]))
    result = np.full((field.shape[0], LAT.size, LON.size), np.nan, dtype=np.float32)
    result[:, first:first + centres.size, :] = coarse
    return result


def points_to_grid(field: np.ndarray) -> np.ndarray:
    """A 0.5 degree point grid (90 N to 90 S, 0 to 359.5 E) averaged to 1 degree cells.

    Each cell uses the points on its edges and in its middle with the weights
    1/4, 1/2 and 1/4 in both directions.
    """
    field = np.roll(field[:, ::-1, :], field.shape[2] // 2, axis=2)
    rows = 0.25 * field[:, 0:-2:2, :] + 0.5 * field[:, 1::2, :] + 0.25 * field[:, 2::2, :]
    east = np.roll(rows, -2, axis=2)
    return (0.25 * rows[:, :, 0::2] + 0.5 * rows[:, :, 1::2]
            + 0.25 * east[:, :, 0::2]).astype(np.float32)


def box(lat_range: tuple[float, float], lon_range: tuple[float, float] | None = None) -> np.ndarray:
    """Boolean (lat, lon) mask; a longitude range may cross the date line."""
    rows = (LAT >= lat_range[0]) & (LAT <= lat_range[1])
    columns = np.ones(LON.size, dtype=bool)
    if lon_range is not None:
        west, east = lon_range
        if west <= east:
            columns = (LON >= west) & (LON <= east)
        else:
            columns = (LON >= west) | (LON <= east)
    return rows[:, None] & columns[None, :]
