"""Structure of the treated-minus-synthetic gap, measured out of sample.

The claim this supports is the mechanism claim: the gap carries a persistent
component that none of the tested intervals model. Two diagnostics, on the
SAME object -- the out-of-sample gap, weights fitted on the first `n_fit` days
and residuals taken over the following `n_oos`, so weight-fitting has not
whitened them:

  1. autocorrelation of the DIFFERENCED gap at lags 1..5
  2. variance ratio of block means at k = 1,2,4,7,14,28, scaled so white noise
     gives 1 at every k

Under a local level model (random walk + noise, signal-to-noise q) these are
not independent: rho1 of the differenced gap is -1/(q+2), and that same q
pins the whole variance-ratio curve. Reporting both without checking they
agree is how the earlier ARIMA(0,1,1) claim went wrong.

    uv run python scripts/run_gap_structure.py --panel favorita --n-reps 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scpanel.estimators.nnls import SimplexSC  # noqa: E402
from scpanel.panels import load_panel  # noqa: E402
from scpanel.paths import RESULTS  # noqa: E402
from scpanel.placebo import _eligible  # noqa: E402

SEED = 20260904
KS = (1, 2, 4, 7, 14, 28)


def _acf(x: np.ndarray, lags: int) -> list[float]:
    x = x - x.mean()
    d = float(x @ x)
    return [float(x[k:] @ x[:-k] / d) if d > 0 else np.nan for k in range(1, lags + 1)]


def _vr(x: np.ndarray, k: int) -> float:
    """h * Var(block means) / Var(x); white noise gives 1 for every k."""
    nb = x.size // k
    if nb < 2:
        return np.nan
    m = x[: nb * k].reshape(nb, k).mean(axis=1)
    v = x.var(ddof=1)
    return float(k * m.var(ddof=1) / v) if v > 0 else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="favorita")
    ap.add_argument("--n-fit", type=int, default=90)
    ap.add_argument("--n-oos", type=int, default=118)
    ap.add_argument("--n-donors", type=int, default=30)
    ap.add_argument("--n-reps", type=int, default=200)
    args = ap.parse_args()

    panel = load_panel(args.panel)
    y = panel.values
    t_total = y.shape[0]
    window = args.n_fit + args.n_oos
    rng = np.random.default_rng(SEED)
    est = SimplexSC()

    acfs, vrs = [], []
    for _ in range(args.n_reps):
        start = int(rng.integers(0, t_total - window + 1))
        block = y[start : start + window, :]
        ok = np.flatnonzero(_eligible(block))
        if ok.size < 3:
            continue
        t_idx = rng.choice(ok, size=1, replace=False)
        pool = np.setdiff1d(ok, t_idx)
        d_idx = rng.choice(pool, size=int(min(args.n_donors, pool.size)), replace=False)

        lg = np.log(block)
        treated, donors = lg[:, t_idx[0]], lg[:, d_idx]
        fit = est.fit(
            treated[: args.n_fit], donors[: args.n_fit],
            treated[args.n_fit :], donors[args.n_fit :],
        )
        gap = treated[args.n_fit :] - donors[args.n_fit :] @ fit.weights
        acfs.append(_acf(np.diff(gap), 5))
        vrs.append([_vr(gap, k) for k in KS])

    A = np.nanmean(np.array(acfs), axis=0)
    V = np.nanmean(np.array(vrs), axis=0)
    q_rho = -1.0 / A[0] - 2.0
    # VR(k) ~ k^(2d) is the long-memory signature. d in (0, 0.5) is stationary
    # long memory; d >= 0.5 would be the unit root the earlier draft assumed.
    slope, intercept = np.polyfit(np.log(KS), np.log(V), 1)
    d_hat = slope / 2.0
    resid = np.log(V) - (slope * np.log(KS) + intercept)
    r2 = 1.0 - resid.var() / np.log(V).var()
    out = {
        "panel": args.panel, "n_reps": len(acfs),
        "n_fit": args.n_fit, "n_oos": args.n_oos,
        "dgap_acf": {f"lag{i+1}": round(float(a), 4) for i, a in enumerate(A)},
        "variance_ratio": {f"k{k}": round(float(v), 4) for k, v in zip(KS, V)},
        "q_implied_by_rho1": round(float(q_rho), 4),
        "d_long_memory": round(float(d_hat), 4),
        "d_fit_r2": round(float(r2), 4),
    }
    (RESULTS / f"gap_structure_{args.panel}.json").write_text(json.dumps(out, indent=2))
    print(f"{args.panel:<9} n={len(acfs)}")
    print("  d(gap) acf  " + "".join(f"{a:8.3f}" for a in A) + "   (lags 1-5)")
    print("  var ratio   " + "".join(f"{v:8.2f}" for v in V) +
          f"   (k={','.join(map(str, KS))})")
    print(f"  q implied by rho1(d gap): {q_rho:.3f}"
          f"   |   long-memory d={d_hat:.3f} (R^2={r2:.3f})")


if __name__ == "__main__":
    main()
