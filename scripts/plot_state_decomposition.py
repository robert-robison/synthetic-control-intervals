"""Why does the level move so much on one panel and not another?

The local level model splits the pre-period into a random-walk level and iid
observation noise. Where that split lands is summarised by the ETS smoothing
constant alpha, and alpha enters the forecast fan with a 3.14x multiplier
against observation noise's 0.189x -- so how the split is made decides the
interval width, and therefore the false positive rate.

This plots the split directly: the residual the level is asked to explain, the
level path it chooses, and how much autocorrelation is left over afterwards.

    uv run python scripts/plot_state_decomposition.py --panels eia930 favorita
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
logging.getLogger("pytensor.graph.rewriting.basic").setLevel(logging.CRITICAL)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scpanel.panels import load_panel  # noqa: E402
from scpanel.paths import RESULTS  # noqa: E402
from scpanel.placebo import _eligible  # noqa: E402

SEED = 20260904
WEEK = 7


def acf(x, lags):
    x = np.asarray(x, float) - np.mean(x)
    d = float(x @ x)
    return [float(x[:-k] @ x[k:] / d) for k in lags]


def fit_level(y_pre, d_pre, dow, draws, tune, seed):
    import pymc as pm

    n = y_pre.size
    scale = float(np.std(y_pre, ddof=1)) or 1.0
    S = np.column_stack([(dow == j).astype(float) for j in range(1, WEEK)])
    with pm.Model():
        s_obs = pm.HalfNormal("sigma_obs", scale)
        s_lvl = pm.HalfNormal("sigma_level", scale / 10.0)
        season = pm.Normal("season", 0.0, scale, shape=WEEK - 1)
        beta = pm.Dirichlet("beta", a=np.ones(d_pre.shape[1]))
        lvl0 = pm.Normal("level0", 0.0, scale)
        z = pm.Normal("z", 0.0, 1.0, shape=n)
        level = pm.Deterministic("level", lvl0 + s_lvl * pm.math.cumsum(z))
        pm.Normal("y", mu=level + pm.math.dot(S, season) + pm.math.dot(d_pre, beta),
                  sigma=s_obs, observed=y_pre)
        idata = pm.sample(draws=draws, tune=tune, chains=2, random_seed=seed,
                          progressbar=False, target_accept=0.9)
    p = idata.posterior
    m = lambda v: p[v].mean(dim=("chain", "draw")).values
    so, sl = float(m("sigma_obs")), float(m("sigma_level"))
    q = (sl / so) ** 2
    return dict(level=m("level"), season=m("season"), beta=m("beta"),
                sigma_obs=so, sigma_level=sl,
                alpha=float((-q + np.sqrt(q * q + 4 * q)) / 2), S=S)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", nargs="+", default=["eia930", "favorita"])
    ap.add_argument("--n-pre", type=int, default=180)
    ap.add_argument("--n-donors", type=int, default=30)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--tune", type=int, default=500)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    n_p = len(args.panels)
    fig, axes = plt.subplots(3, n_p, figsize=(7.0 * n_p, 9.6), squeeze=False)

    for col, name in enumerate(args.panels):
        panel = load_panel(name)
        Y, idx = panel.values, panel.wide.index
        rng = np.random.default_rng(args.seed)
        while True:
            s = int(rng.integers(0, Y.shape[0] - args.n_pre + 1))
            blk = Y[s : s + args.n_pre]
            ok = np.flatnonzero(_eligible(blk))
            if ok.size >= args.n_donors + 1:
                break
        ti = rng.choice(ok, 1)[0]
        di = rng.choice(np.setdiff1d(ok, [ti]), args.n_donors, replace=False)
        y = np.log(blk[:, ti])
        d = np.log(blk[:, di])
        dow = idx[s : s + args.n_pre].dayofweek.to_numpy()
        dates = idx[s : s + args.n_pre]

        f = fit_level(y, d, dow, args.draws, args.tune, args.seed)
        donor_fit = d @ f["beta"]
        seasonal = f["S"] @ f["season"]
        target = y - donor_fit - seasonal   # what the level must explain
        resid = target - f["level"]         # what it calls noise

        ax = axes[0][col]
        ax.plot(dates, y, color="black", lw=1.0, label="treated (log)")
        ax.plot(dates, donor_fit + seasonal + f["level"], color="tab:blue", lw=1.0,
                alpha=0.85, label="full fit")
        ax.set_title(f"{name}\nalpha={f['alpha']:.3f}   sigma_level={f['sigma_level']:.4f}   "
                     f"sigma_obs={f['sigma_obs']:.4f}", fontsize=10)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)

        ax = axes[1][col]
        ax.plot(dates, target, color="grey", lw=0.9,
                label="residual after donors + weekday")
        ax.plot(dates, f["level"], color="crimson", lw=1.7, label="fitted level")
        ax.fill_between(dates, f["level"] - 1.96 * f["sigma_obs"],
                        f["level"] + 1.96 * f["sigma_obs"], color="crimson",
                        alpha=0.15, lw=0, label="+/-1.96 sigma_obs")
        share = float(np.var(f["level"]) / np.var(target)) if np.var(target) > 0 else np.nan
        ax.set_title(f"level absorbs {share:.0%} of that residual's variance", fontsize=10)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)

        ax = axes[2][col]
        lags = list(range(1, 15))
        ax.bar([l - 0.2 for l in lags], acf(target, lags), width=0.4, color="grey",
               label="before the level")
        ax.bar([l + 0.2 for l in lags], acf(resid, lags), width=0.4, color="crimson",
               label="left over after the level")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xlabel("lag (days)", fontsize=8)
        ax.set_title("autocorrelation the level had to absorb", fontsize=10)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)

    fig.suptitle("Where the variance goes: random-walk level vs observation noise",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = RESULTS / "state_decomposition.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
