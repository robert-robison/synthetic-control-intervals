"""Which panel property actually breaks calibration?

Isolates three candidate channels on synthetic panels where each can be varied
one at a time, holding everything else fixed:

  A. cross-unit correlation (a common factor)  -- the original hypothesis
  B. serial correlation in the idiosyncratic component
  C. overfitting the donor pool (donors relative to pre-period length)

    uv run python scripts/run_mechanism.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scpanel.fingerprint import panel_fingerprint
from scpanel.panel import Panel
from scpanel.paths import RESULTS, ensure_dirs
from scpanel.placebo import PlaceboConfig, run_placebos
from scpanel.synthetic import make_panel

SEED = 20260904
N_REPS = 600


def ar_panel(
    ar: float,
    n_units: int = 60,
    n_periods: int = 500,
    rho: float = 0.6,
    idio_sd: float = 0.3,
    seed: int = 11,
) -> Panel:
    """Common factor plus an AR(1) idiosyncratic component of unit variance."""
    rng = np.random.default_rng(seed)
    common = rng.normal(size=(n_periods, 1))
    e = rng.normal(size=(n_periods, n_units))
    x = np.zeros_like(e)
    for t in range(1, n_periods):
        x[t] = ar * x[t - 1] + np.sqrt(1 - ar**2) * e[t]
    logs = 5.0 + np.sqrt(rho) * common + np.sqrt(1 - rho) * idio_sd * x
    idx = pd.date_range("2015-01-01", periods=n_periods, freq="D")
    cols = [f"u{i}" for i in range(n_units)]
    return Panel(
        name=f"ar{ar}",
        outcome="y",
        wide=pd.DataFrame(np.exp(logs), index=idx, columns=cols),
        units=pd.DataFrame(index=pd.Index(cols, name="unit")),
    )


def _row(panel: Panel, cfg: PlaceboConfig, **extra) -> dict:
    res = run_placebos(panel, cfg, seed=SEED)
    fp = panel_fingerprint(panel)
    return {
        **extra,
        "mean_pairwise_corr": round(fp["mean_pairwise_corr"], 3),
        "pc1_share": round(fp["pc1_share"], 3),
        "fit_ratio": round(res["fit_ratio"].mean(), 3),
        "gap_ar1": round(res["gap_ar1"].mean(), 3),
        "fpr": round(res["reject"].mean(), 3),
        "fpr_block": round(res["reject_block"].mean(), 3),
    }


def main() -> None:
    ensure_dirs()
    base = dict(n_post=14, n_reps=N_REPS, rank_inference=False)

    print("A. cross-unit correlation only (the original hypothesis)")
    a = [
        _row(
            make_panel(n_units=40, n_periods=500, rho=rho, seed=11),
            PlaceboConfig(n_pre=180, n_donors=15, **base),
            common_factor_share=rho,
        )
        for rho in (0.0, 0.3, 0.6, 0.8, 0.95)
    ]
    print(pd.DataFrame(a).to_string(index=False), "\n")

    print("B. serial correlation in the idiosyncratic component")
    b = [
        _row(
            ar_panel(ar),
            PlaceboConfig(n_pre=180, n_donors=15, **base),
            idio_ar1=ar,
        )
        for ar in (0.0, 0.3, 0.6, 0.85)
    ]
    print(pd.DataFrame(b).to_string(index=False), "\n")

    print("C. donor pool size vs pre-period length")
    c = [
        _row(
            make_panel(n_units=60, n_periods=500, rho=0.6, seed=11),
            PlaceboConfig(n_pre=n_pre, n_donors=nd, **base),
            n_pre=n_pre,
            n_donors=nd,
        )
        for n_pre in (60, 180)
        for nd in (5, 15, 30, 45)
    ]
    print(pd.DataFrame(c).to_string(index=False))

    out = {"seed": SEED, "n_reps": N_REPS, "correlation": a, "serial": b, "overfit": c}
    (RESULTS / "mechanism.json").write_text(json.dumps(out, indent=2))
    df = pd.concat(
        [pd.DataFrame(x).assign(channel=n) for x, n in
         [(a, "correlation"), (b, "serial"), (c, "overfit")]],
        ignore_index=True,
    )
    df.to_csv(RESULTS / "mechanism.csv", index=False)
    print("\nwrote results/mechanism.{csv,json}")


if __name__ == "__main__":
    main()
