"""Power curves, derived from the null arm rather than simulated.

The estimator is fitted on the pre-period alone and an injected lift touches
only the post period, so

    att_injected = att_null + att_true

exactly, with the interval width unchanged (verified to 2e-16). Power at any
lift is therefore already contained in a placebo run:

    reject(tau)  <=>  |att_null + log1p(tau)| > half-width

No effects need simulating, which also means a team can size an experiment from
their own history before committing any budget.

The permutation arm comes from test inversion: reject(tau) iff tau falls outside
the replicate's inverted interval.

    uv run python scripts/run_power.py

Writes results/power_curves.{csv,json} and results/power_curves.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scpanel.paths import RESULTS, ensure_dirs  # noqa: E402

PANELS = ("favorita", "m5", "eia930")
GRID = np.concatenate([np.arange(0.0, 0.51, 0.005)])


def _arms(panel: str):
    """(label, ci_low, ci_high) per arm. Every arm is reduced to its interval,
    because that is the arm's own decision rule: the Bayesian arms report a
    percentile interval, which is not symmetric about the point estimate, so
    `|att| > half-width` is a different -- and slightly wrong -- test. Reading
    the stored endpoints instead makes power at tau=0 reproduce the arm's
    published false positive rate exactly."""
    n = pd.read_csv(RESULTS / f"null_{panel}.csv")
    out = [("NNLS pre-period SE", n["ci_low"].to_numpy(), n["ci_high"].to_numpy())]
    if "ci_low_rank" in n:
        r = n.dropna(subset=["ci_low_rank"])
        out.append(("permutation (inverted)",
                    r["ci_low_rank"].to_numpy(), r["ci_high_rank"].to_numpy()))
    p = RESULTS / f"bayes_local_level_{panel}.csv"
    if p.exists():
        b = pd.read_csv(p)
        out.append(("local level + donors",
                    b["ci_low"].to_numpy(), b["ci_high"].to_numpy()))
    return out


def power(lo, hi, tau):
    """Rejection rate at lift tau, from the null-arm replicates.

    An injected lift shifts the estimate and its interval rigidly by log1p(tau),
    so rejecting at tau is the same as the null interval failing to cover -tau.
    """
    shift = np.log1p(tau)
    return float(np.mean((lo + shift > 0) | (hi + shift < 0)))


def main() -> None:
    ensure_dirs()
    rows = []
    fig, axes = plt.subplots(1, len(PANELS), figsize=(5.4 * len(PANELS), 4.3),
                             sharey=True)
    for ax, panel in zip(axes, PANELS):
        for label, lo, hi in _arms(panel):
            curve = [power(lo, hi, t) for t in GRID]
            # smallest lift reaching 80% power, the usual planning target
            hit = [t for t, p in zip(GRID, curve) if p >= 0.8]
            mde80 = hit[0] if hit else np.nan
            rows.append({
                "panel": panel, "method": label,
                "fpr_at_zero": curve[0],
                "mde_50pct_power": next((t for t, p in zip(GRID, curve) if p >= 0.5), np.nan),
                "mde_80pct_power": mde80,
                **{f"power_at_{int(100*t)}pct": power(lo, hi, t)
                   for t in (0.05, 0.10, 0.20, 0.30)},
            })
            ax.plot(100 * GRID, curve, lw=1.8, label=label)
        ax.axhline(0.8, color="grey", ls=":", lw=0.9)
        ax.axhline(0.05, color="grey", ls=":", lw=0.9)
        ax.set_title(panel, fontsize=11)
        ax.set_xlabel("true lift (%)")
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("power (rejection rate)")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(
        "Power derived from the null arm — dotted lines at nominal 5% and 80% power",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(RESULTS / "power_curves.png", dpi=140)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "power_curves.csv", index=False)
    (RESULTS / "power_curves.json").write_text(json.dumps(rows, indent=2))
    show = df.copy()
    for c in show.columns:
        if c.startswith(("power_at", "fpr")):
            show[c] = (100 * show[c]).round(0).astype(int).astype(str) + "%"
        if c.startswith("mde"):
            show[c] = (100 * show[c]).round(1).astype(str) + "%"
    print(show.to_string(index=False))
    print("\nwrote results/power_curves.{csv,json,png}")


if __name__ == "__main__":
    main()
