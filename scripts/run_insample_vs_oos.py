"""In-sample residual spread against out-of-sample daily error, by post-period day.

A direct check for overfitting. For each exported placebo window (the main design:
180-day pre-period, 28-day post-period), fit simplex weights on the pre-period and
standardise each post-period day's gap by the in-sample residuals:

    z_d = (gap on post day d - mean pre gap) / sd(pre gap)

If the in-sample residuals were an honest guide to a single day's error, RMS(z)
would be about 1 at every d. Overfitting alone makes it larger by a constant factor
from day 1; drift makes it grow with d.

The test depends on the 28-day mean. Its error in naive-SE units, RMS(mean(z) * sqrt(28)),
factors into the daily size, RMS(z) over all 28 days, times a failure-to-average term
(their ratio), which is 1 when daily errors are independent.

    uv run python scripts/run_insample_vs_oos.py

Writes results/insample_vs_oos.csv (one row per panel).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scpanel.estimators.nnls import solve_simplex
from scpanel.paths import RESULTS

N_PRE = 180
PANELS = ["favorita", "m5", "eia930", "cta", "rossmann"]
BUCKETS = {"day1": (0, 1), "days1_7": (0, 7), "days8_14": (7, 14), "days15_28": (14, 28)}


def standardised_post_gaps(windows: pd.DataFrame) -> np.ndarray:
    zs = []
    for _, g in windows.groupby("rep"):
        g = g.sort_values("t")
        x = g.filter(regex=r"^x\d+$").dropna(axis=1).to_numpy()
        y = g["y"].to_numpy()
        w = solve_simplex(y[:N_PRE], x[:N_PRE])
        gap = y - x @ w
        pre = gap[:N_PRE]
        zs.append((gap[N_PRE:] - pre.mean()) / pre.std(ddof=1))
    return np.array(zs)


def main() -> None:
    rows = []
    for p in PANELS:
        z = standardised_post_gaps(pd.read_csv(RESULTS / f"windows_{p}.csv"))
        rows.append({"panel": p, "n_windows": len(z),
                     **{f"rms_{k}": float(np.sqrt(np.mean(z[:, a:b] ** 2)))
                        for k, (a, b) in BUCKETS.items()}})
        size = np.sqrt(np.mean(z ** 2))
        mean_err = np.sqrt(np.mean((z.mean(axis=1) * np.sqrt(z.shape[1])) ** 2))
        rows[-1].update(size_28d=float(size), mean_vs_naive_se=float(mean_err),
                        non_averaging=float(mean_err / size))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "insample_vs_oos.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
