"""Does weight fitting remove slow variation from the gap more than fast?

Uses the same windows as run_gap_structure.py (seed, 90-day fit, 118-day
out-of-sample stretch, 30 donors, 200 windows). On the 118 out-of-sample days
the gap is computed twice:

  oos: weights fitted on the 90 days before
  ins: weights fitted on those 118 days themselves

Same days, same length, same centring, so any difference comes from fitting.
Reports the in/out ratio of the daily gap variance and of the variance of its
28-day means, and the 28-day variance ratio under each fit.

    uv run python scripts/run_fit_absorbs.py

Writes results/fit_absorbs.csv (one row per panel).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scpanel.estimators.nnls import solve_simplex
from scpanel.panels import load_panel
from scpanel.paths import RESULTS
from scpanel.placebo import _eligible

SEED = 20260904
N_FIT, N_OOS, N_DONORS, N_REPS, K = 90, 118, 30, 200, 28
PANELS = ["favorita", "m5", "eia930", "cta", "rossmann"]


def _stats(gap: np.ndarray) -> tuple[float, float]:
    g = gap - gap.mean()
    nb = g.size // K
    means = g[: nb * K].reshape(nb, K).mean(axis=1)
    return g.var(ddof=1), means.var(ddof=1)


def run(panel: str) -> dict:
    y = load_panel(panel).values
    rng = np.random.default_rng(SEED)
    window = N_FIT + N_OOS
    out = {"oos": [], "ins": []}
    for _ in range(N_REPS):
        start = int(rng.integers(0, y.shape[0] - window + 1))
        block = y[start : start + window]
        ok = np.flatnonzero(_eligible(block))
        if ok.size < 3:
            continue
        t = rng.choice(ok, size=1, replace=False)[0]
        pool = np.setdiff1d(ok, [t])
        d = rng.choice(pool, size=int(min(N_DONORS, pool.size)), replace=False)
        tr, dn = np.log(block[:, t]), np.log(block[:, d])
        fits = {"oos": solve_simplex(tr[:N_FIT], dn[:N_FIT]),
                "ins": solve_simplex(tr[N_FIT:], dn[N_FIT:])}
        for key, w in fits.items():
            out[key].append(_stats(tr[N_FIT:] - dn[N_FIT:] @ w))
    o, i = np.mean(out["oos"], axis=0), np.mean(out["ins"], axis=0)
    return {"panel": panel, "n_windows": len(out["oos"]),
            "daily_var_in_over_out": i[0] / o[0],
            "mean28_var_in_over_out": i[1] / o[1],
            "vr28_oos": K * np.mean([m / v for v, m in out["oos"]]),
            "vr28_ins": K * np.mean([m / v for v, m in out["ins"]])}


def main() -> None:
    res = pd.DataFrame([run(p) for p in PANELS])
    res.to_csv(RESULTS / "fit_absorbs.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
