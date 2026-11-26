"""The area mean in NumPy, Dask, C++ and Fortran, with a speed comparison.

The compiled versions need g++ and gfortran (Linux or WSL) and are built into
build/ on first use.

Usage: python -m owcc.kernels
"""

from __future__ import annotations

import ctypes
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from owcc.download import ROOT

BUILD = ROOT / "build"
OUT = ROOT / "outputs" / "benchmark"
COMPILERS = {
    "cpp": ("g++", ["-O3", "-march=native", "-fPIC", "-shared"], "area_mean.cpp"),
    "fortran": ("gfortran", ["-O3", "-march=native", "-fPIC", "-shared"], "area_mean.f90"),
}


def available() -> list[str]:
    if platform.system() == "Windows":
        return []
    return [name for name, (compiler, _, _) in COMPILERS.items() if shutil.which(compiler)]


def compile_kernel(language: str) -> Path:
    compiler, flags, source = COMPILERS[language]
    source_path = ROOT / "kernels" / source
    library = BUILD / f"area_mean_{language}.so"
    if not library.exists() or library.stat().st_mtime < source_path.stat().st_mtime:
        BUILD.mkdir(exist_ok=True)
        subprocess.run([compiler, *flags, str(source_path), "-o", str(library)], check=True,
                       cwd=BUILD)
    return library


def area_mean_numpy(field: np.ndarray, weight: np.ndarray) -> np.ndarray:
    valid = np.isfinite(field)
    total = valid @ weight
    summed = np.where(valid, field, 0.0) @ weight
    return np.where(total > 0, summed / np.where(total > 0, total, 1.0), np.nan)


def area_mean_dask(field: np.ndarray, weight: np.ndarray, chunk: int = 48) -> np.ndarray:
    import dask.array as da

    data = da.from_array(field, chunks=(chunk, -1))
    parts = data.map_blocks(area_mean_numpy, weight, drop_axis=1, dtype=np.float64)
    return parts.compute(scheduler="threads")


def area_mean_compiled(language: str):
    library = ctypes.CDLL(str(compile_kernel(language)))
    function = getattr(library, f"area_mean_{language}")
    floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    count = ctypes.c_long
    # both libraries take the two sizes by value, so one signature serves both
    function.argtypes = [floats, doubles, count, count, doubles]
    function.restype = None

    def call(field: np.ndarray, weight: np.ndarray) -> np.ndarray:
        result = np.empty(field.shape[0])
        function(np.ascontiguousarray(field, np.float32),
                 np.ascontiguousarray(weight, np.float64),
                 field.shape[0], field.shape[1], result)
        return result

    return call


def sample(steps: int = 396, cells: int = 64800, seed: int = 1):
    """Random data with the size and the share of missing cells of the vapour cube."""
    rng = np.random.default_rng(seed)
    field = rng.gamma(4.0, 6.0, (steps, cells)).astype(np.float32)
    field[rng.random(field.shape) < 0.45] = np.nan
    return field, rng.random(cells) + 0.1


def benchmark(repeats: int = 7) -> dict:
    field, weight = sample()
    versions = {"numpy": area_mean_numpy, "dask": area_mean_dask}
    versions.update({name: area_mean_compiled(name) for name in available()})
    reference = area_mean_numpy(field, weight)
    results = {}
    for name, function in versions.items():
        seconds = []
        for _ in range(repeats):
            start = time.perf_counter()
            value = function(field, weight)
            seconds.append(time.perf_counter() - start)
        results[name] = {
            "median_seconds": float(np.median(seconds)),
            "largest_difference_from_numpy": float(np.max(np.abs(value - reference))),
        }
    return {"shape": list(field.shape), "repeats": repeats, "system": platform.system(),
            "processor": platform.processor() or platform.machine(), "results": results}


def main() -> int:
    report = benchmark()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"area_mean_{report['system'].lower()}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
