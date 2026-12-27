"""What the drift looks like: treated units against their synthetic controls.

The gap between a treated unit and its synthetic control is near zero in the
fitting window by construction, and then wanders. The wandering is what limits
detection: it is the part of the treated unit's movement the donor pool cannot
span, and nothing distinguishes it from a treatment effect.

The third row is the point. The standard error assumes the gap's running mean
collapses like sigma/sqrt(h); the realised envelope barely narrows, because the
drift is one draw per experiment window rather than one per day.

    uv run python scripts/plot_drift.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scpanel.estimators.nnls import solve_simplex  # noqa: E402
from scpanel.panels import load_panel  # noqa: E402
from scpanel.paths import RESULTS  # noqa: E402
from scpanel.placebo import _eligible  # noqa: E402

SEED = 20260904


def draw(panel, n_pre, n_post, n_donors, rng):
    Y = panel.values
    w_len = n_pre + n_post
    while True:
        s = int(rng.integers(0, Y.shape[0] - w_len + 1))
        blk = Y[s : s + w_len]
        ok = np.flatnonzero(_eligible(blk))
        if ok.size >= n_donors + 1:
            break
    ti = rng.choice(ok, 1)[0]
    di = rng.choice(np.setdiff1d(ok, [ti]), n_donors, replace=False)
    y, d = np.log(blk[:, ti]), np.log(blk[:, di])
    w = solve_simplex(y[:n_pre], d[:n_pre])
    return y, d @ w, panel.wide.index[s : s + w_len], str(panel.wide.columns[ti])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", nargs="+", default=["favorita", "m5", "eia930"])
    ap.add_argument("--n-pre", type=int, default=180)
    ap.add_argument("--n-post", type=int, default=168)
    ap.add_argument("--n-donors", type=int, default=30)
    ap.add_argument("--n-reps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    n_p = len(args.panels)
    fig, axes = plt.subplots(3, n_p, figsize=(6.2 * n_p, 11.0), squeeze=False)
    h = np.arange(1, args.n_post + 1)

    for col, name in enumerate(args.panels):
        panel = load_panel(name)
        rng = np.random.default_rng(args.seed)
        gaps = []
        example = None
        for i in range(args.n_reps):
            y, sc, dates, unit = draw(panel, args.n_pre, args.n_post, args.n_donors, rng)
            gaps.append(y - sc)
            if i == 0:
                example = (y, sc, dates, unit)
        gaps = np.array(gaps)
        pre_sd = gaps[:, : args.n_pre].std(axis=1).mean()

        # 1. one unit against its synthetic control
        y, sc, dates, unit = example
        ax = axes[0][col]
        ax.plot(dates, y, color="black", lw=0.9, label="treated unit")
        ax.plot(dates, sc, color="tab:blue", lw=0.9, alpha=0.85, label="synthetic control")
        ax.axvspan(dates[0], dates[args.n_pre - 1], color="grey", alpha=0.13)
        ax.set_title(f"{name} — {unit}\nshaded = fitting window", fontsize=10)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)

        # 2. the gap, many replicates
        ax = axes[1][col]
        idx = np.arange(-args.n_pre, args.n_post)
        for g in gaps[:40]:
            ax.plot(idx, g, color="tab:red", lw=0.5, alpha=0.18)
        ax.axvspan(-args.n_pre, 0, color="grey", alpha=0.13)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("days from treatment date", fontsize=8)
        ax.set_title("gap = treated − synthetic control (40 replicates)", fontsize=10)
        ax.tick_params(labelsize=7)

        # 3. the running mean of the gap, against what the standard error assumes
        run = np.cumsum(gaps[:, args.n_pre :], axis=1) / h
        lo, hi = np.percentile(run, [2.5, 97.5], axis=0)
        ax = axes[2][col]
        ax.fill_between(h, lo, hi, color="tab:red", alpha=0.18, lw=0,
                        label="realised 95% envelope")
        # Individual experiments: each running mean settles somewhere and stays
        # there, rather than converging on zero. That settling point is the drift,
        # and it is indistinguishable from a treatment effect.
        for r in run[:40]:
            ax.plot(h, r, color="tab:red", lw=0.6, alpha=0.35)
        naive = 1.96 * pre_sd / np.sqrt(h)
        ax.plot(h, naive, color="black", ls="--", lw=1.3,
                label="what sd(gap)/√h assumes")
        ax.plot(h, -naive, color="black", ls="--", lw=1.3)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xlabel("experiment length (days)", fontsize=8)
        ax.set_ylabel("average gap over the window", fontsize=8)
        ax.set_title("the standard error assumes this collapses. it does not.",
                     fontsize=10)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)

    fig.suptitle(
        "Synthetic-control drift: the gap the donors cannot span, and why averaging does not remove it",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = RESULTS / "drift.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
