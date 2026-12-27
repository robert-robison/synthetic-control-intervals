"""Plot what each counterfactual actually predicts, with its interval.

Aggregate false positive rates say a procedure is miscalibrated but not why.
This draws the thing being decided on: the treated series through the pre and
post window, each method's counterfactual, and its 95% band. A method whose
band is visibly too tight around a counterfactual that drifts away from the
truth is the failure mode the rate is summarising.

    uv run python scripts/plot_counterfactuals.py --panel favorita
"""
from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

warnings.filterwarnings("ignore")
# A pytensor graph-rewrite pass raises a benign int8 OverflowError it then
# swallows; it floods stderr without affecting sampling.
logging.getLogger("pytensor.graph.rewriting.basic").setLevel(logging.CRITICAL)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scpanel.panels import load_panel  # noqa: E402
from scpanel.paths import RESULTS  # noqa: E402
from scpanel.placebo import _eligible  # noqa: E402

SEED = 20260904


def methods(seed: int, draws: int, tune: int):
    from scpanel.estimators import SimplexSC
    from scpanel.estimators.bayes_ar import BayesARSC
    from scpanel.estimators.bayes_ll import BayesLocalLevelSC

    kw = dict(draws=draws, tune=tune, chains=2, random_seed=seed)
    return [
        ("NNLS + pre-period SE", SimplexSC(), "tab:red"),
        ("AR(1) errors + donors", BayesARSC(use_donors=True, **kw), "tab:orange"),
        ("local level + donors", BayesLocalLevelSC(use_donors=True, **kw), "tab:blue"),
        ("local level, NO donors", BayesLocalLevelSC(use_donors=False, **kw), "tab:green"),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="favorita")
    ap.add_argument("--n-pre", type=int, default=180)
    ap.add_argument("--n-post", type=int, default=28)
    ap.add_argument("--n-donors", type=int, default=30)
    ap.add_argument("--n-windows", type=int, default=3)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--tune", type=int, default=500)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    panel = load_panel(args.panel)
    y_all = panel.values
    t_total, n_units = y_all.shape
    window = args.n_pre + args.n_post
    rng = np.random.default_rng(args.seed)

    specs = methods(args.seed, args.draws, args.tune)
    fig, axes = plt.subplots(
        len(specs), args.n_windows,
        figsize=(5.2 * args.n_windows, 2.9 * len(specs)),
        sharex="col", squeeze=False,
    )

    for col in range(args.n_windows):
        # Same replicate construction the placebo harness uses.
        while True:
            start = int(rng.integers(0, t_total - window + 1))
            block = y_all[start : start + window, :]
            ok = np.flatnonzero(_eligible(block))
            if ok.size >= args.n_donors + 1:
                break
        treated_idx = rng.choice(ok, size=1)[0]
        pool = np.setdiff1d(ok, [treated_idx])
        donor_idx = rng.choice(pool, size=min(args.n_donors, pool.size), replace=False)

        treated = np.log(block[:, treated_idx])
        donors = np.log(block[:, donor_idx])
        y_pre, y_post = treated[: args.n_pre], treated[args.n_pre :]
        d_pre, d_post = donors[: args.n_pre], donors[args.n_pre :]
        dates = panel.wide.index[start : start + window]
        unit = panel.wide.columns[treated_idx]

        for row, (label, est, colour) in enumerate(specs):
            ax = axes[row][col]
            fit = est.fit(y_pre, d_pre, y_post, d_post)
            cf_mean = y_post - fit.post_gap
            fitted_pre = y_pre - fit.pre_gap

            ax.plot(dates, treated, color="black", lw=1.0, label="actual", zorder=3)
            ax.plot(dates[: args.n_pre], fitted_pre, color=colour, lw=0.9,
                    alpha=0.55, ls="--", label="in-sample fit")
            ax.plot(dates[args.n_pre :], cf_mean, color=colour, lw=1.6,
                    label="counterfactual")
            if fit.cf_post_lo is not None:
                ax.fill_between(dates[args.n_pre :], fit.cf_post_lo, fit.cf_post_hi,
                                color=colour, alpha=0.22, lw=0, label="95% band")
            ax.axvline(dates[args.n_pre], color="grey", lw=0.9, ls=":")

            # The decision actually being made is about the 28-day average.
            covered = fit.ci_low <= 0.0 <= fit.ci_high
            ax.set_title(
                f"{label} — {unit}\nATT {fit.att:+.3f}  95% CI "
                f"[{fit.ci_low:+.3f}, {fit.ci_high:+.3f}]  "
                f"{'no effect called' if covered else 'FALSE POSITIVE'}",
                fontsize=8, color="black" if covered else "crimson",
            )
            ax.tick_params(labelsize=7)
            if row == 0 and col == 0:
                ax.legend(fontsize=6, loc="best", framealpha=0.9)

    fig.suptitle(
        f"{args.panel}: counterfactuals and 95% intervals under the null "
        f"(no treatment applied; every rejection is a false positive)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = RESULTS / f"counterfactuals_{args.panel}.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
