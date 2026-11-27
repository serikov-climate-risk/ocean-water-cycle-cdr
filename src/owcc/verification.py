"""How sure the comparison of the 1D-Var with the other estimates is.

Cases at the same station are not independent, so the interval of a difference in
root mean square error comes from drawing whole stations with replacement. The
second table checks the uncertainty stated by the 1D-Var: for a correct one about
68 % of the errors lie within one standard deviation and 95 % within two.

Usage: python -m owcc.verification  (after owcc.onedvar)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from owcc.download import ROOT

OUT = ROOT / "outputs" / "onedvar"
OTHERS = ("statistical", "era5", "background")
DRAWS = 5000
LIMIT = 10.0  # cost limit of an accepted retrieval, twice the number of channels


def rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(error ** 2)))


def differences(test: pd.DataFrame, draws: int = DRAWS, seed: int = 1) -> pd.DataFrame:
    """RMSE of the 1D-Var minus the RMSE of each other estimate, with a 95 % interval."""
    rng = np.random.default_rng(seed)
    stations = test["station"].unique()
    groups = [np.flatnonzero(test["station"].to_numpy() == s) for s in stations]
    truth = test["sonde_vapour"].to_numpy()
    own = test["onedvar_vapour"].to_numpy() - truth
    rows = []
    for other in OTHERS:
        error = test[f"{other}_vapour"].to_numpy() - truth
        sample = []
        for _ in range(draws):
            chosen = np.concatenate(
                [groups[k] for k in rng.integers(0, len(groups), len(groups))])
            sample.append(rmse(own[chosen]) - rmse(error[chosen]))
        low, high = np.percentile(sample, [2.5, 97.5])
        rows.append({"other": other, "rmse_difference": rmse(own) - rmse(error),
                     "low": float(low), "high": float(high), "n": len(test),
                     "stations": len(groups)})
    return pd.DataFrame(rows)


def coverage(test: pd.DataFrame) -> pd.DataFrame:
    """Share of the accepted errors within one and two stated standard deviations."""
    part = test[test["converged"] & (test["cost"] <= LIMIT)]
    error = np.abs(part["onedvar_vapour"] - part["sonde_vapour"])
    return pd.DataFrame([{"standard_deviations": k, "expected": expected,
                          "found": float(np.mean(error <= k * part["onedvar_sigma"])),
                          "n": len(part)}
                         for k, expected in ((1, 0.683), (2, 0.954))])


def main() -> int:
    test = pd.read_csv(OUT / "test_retrievals.csv")
    for name, table in (("differences", differences(test)), ("coverage", coverage(test))):
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.4g")
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
