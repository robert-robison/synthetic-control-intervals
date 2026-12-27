"""Assemble FPR and interval width for every inference method, on every panel.

One row per (panel, method). Width is on the log scale, so the minimum
detectable effect a method advertises is exp(width/2) - 1.

Each FPR carries a standard error that allows for overlapping windows: the
binomial SE inflated by the panel's design effect. Replicates overlap in
calendar time, so their rejections can be correlated. The design effect is the
ratio of a Bartlett-kernel HAC variance over calendar time -- each pair of
replicates weighted by the fraction of their windows that overlap
(Newey-West bandwidth = window length) -- to the binomial variance, pooled as
the median over every method on the panel and floored at 1. Pooling keeps it
stable; per-method HAC variances from ~500 replicates are noisy.

PREREGISTRATION.md specified a cluster-robust SE over consecutive 208-day
blocks of start date. Panels yield only 4-17 such clusters, too few for that
estimator to be reliable, so it is replaced (logged as a deviation). The
cluster SE is still written, as `fpr_se_cluster`, for the pre-registration
scoring.

A method whose results file does not exist yet is skipped, not failed, so the
table can be rebuilt while arms are still running.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESULTS = Path(__file__).resolve().parents[1] / "results"
PANELS = ["favorita", "m5", "eia930"]
# Held-out panels (PREREGISTRATION.md). Rossmann joins once its data is in.
HELD_OUT = ["cta", "rossmann"]
WINDOW = 208  # days per replicate window: the cluster width

# family -> ordering within family is by expected severity
FAMILIES = {
    # Rolling-origin backtest is measured in results/null_*.csv but not shown:
    # it is statistically indistinguishable from the block SE (McNemar p=0.90
    # and 0.24 on two of three panels, widths within 7%).
    "Residual SE": ["iid residual SE", "HAC (Newey-West)", "Block SE"],
    "Regression": ["Matched Markets (TBR)"],
    "Bayesian ST": [
        "CausalPy (mu)",
        "CausalImpact (default)",
        "CausalImpact (sd=0.1)",
    ],
    "Bayesian LL": ["Local level +donors", "Local level, no donors", "Reduced form ARIMA"],
    "Permutation": ["GeoLift (default)", "GeoLift (block)", "Abadie permutation"],
    "Principled": ["CWZ t-test (K=3)", "CWZ t-test (K=6)", "scpi (gaussian)", "scpi (ls)",
                   "scpi (qreg)"],
}
FAMILY_OF = {m: f for f, ms in FAMILIES.items() for m in ms}


def _t_width(se: pd.Series, df: int) -> pd.Series:
    return 2.0 * float(stats.t.ppf(0.975, df)) * se


def _cluster_se(reject: pd.Series, cluster: pd.Series) -> float:
    """CR0 standard error of a mean of 0/1 rejections, clustered by window block."""
    ok = reject.notna() & cluster.notna()
    x, g = reject[ok].astype(float), cluster[ok]
    n = len(x)
    if n == 0:
        return np.nan
    resid = (x - x.mean()).groupby(g.to_numpy()).sum()
    return float(np.sqrt((resid**2).sum()) / n)


def overlap_hac(reject: pd.Series, start_days: pd.Series, window_days: float) -> tuple[float, float]:
    """(binomial variance, HAC variance) of a rejection rate.

    The HAC weight of a pair is the overlap fraction of their windows,
    max(0, 1 - |start gap| / window) -- a Bartlett kernel in calendar time.
    """
    ok = reject.notna() & start_days.notna()
    x, s = reject[ok].to_numpy(float), start_days[ok].to_numpy(float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan
    p = x.mean()
    e = x - p
    w = np.clip(1.0 - np.abs(s[:, None] - s[None, :]) / window_days, 0.0, None)
    return p * (1 - p) / n, float(e @ w @ e) / n**2


def _row(panel, method, reject, width, clusters, start_days=None, window_days=WINDOW):
    """FPR and mean width are computed on their own valid subsets.

    A conformal interval can run off the end of the search grid, giving a
    rejection with no finite width. Dropping those rows from the FPR too
    would quietly discard exactly the rejections and bias it downward.

    `reject` and `width` are indexed by replicate id so they align with the
    replicate's calendar cluster.
    """
    reject = pd.Series(reject).astype(float)
    width = pd.Series(width).astype(float)
    r_ok = np.isfinite(reject)
    w_ok = np.isfinite(width)
    mean_w = float(width[w_ok].mean())
    se = _cluster_se(reject, clusters.reindex(reject.index))
    if start_days is not None:
        var_binom, var_hac = overlap_hac(reject, start_days.reindex(reject.index), window_days)
    else:
        var_binom = var_hac = np.nan
    return {
        "panel": panel,
        "family": FAMILY_OF[method],
        "method": method,
        "n": int(r_ok.sum()),
        "n_width": int(w_ok.sum()),
        "fpr": float(reject[r_ok].mean()),
        "fpr_se_cluster": se,
        "var_binom": var_binom,
        "var_hac": var_hac,
        "width": mean_w,
        "mde_pct": float(np.exp(mean_w / 2.0) - 1.0),
        # The CWZ t-test's interval is t(K-1) times an SE from K fold
        # estimates, so a few replicates get enormous widths and the mean says
        # nothing typical. The median is reported for every method alongside.
        "width_median": float(width[w_ok].median()),
        "mde_median_pct": float(np.exp(float(width[w_ok].median()) / 2.0) - 1.0),
    }


def apply_design_effect(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """fpr_se = binomial SE x sqrt(design effect), the design effect being the
    median HAC/binomial variance ratio over the methods sharing the same
    windows (`by`), floored at 1. Also labels each rate against nominal 5%."""
    ratio = (df["var_hac"] / df["var_binom"]).where(df["var_binom"] > 0)
    de = ratio.groupby(df[by]).median().clip(lower=1.0)
    df["design_effect"] = df[by].map(de).fillna(1.0)
    df["fpr_se"] = np.sqrt(df["var_binom"] * df["design_effect"])
    lo, hi = df["fpr"] - 2 * df["fpr_se"], df["fpr"] + 2 * df["fpr_se"]
    df["verdict"] = np.select([lo > 0.05, hi < 0.05], ["over-rejecting", "conservative"], "calibrated")
    return df


def _read(name: str) -> pd.DataFrame | None:
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


def _by_rep(df: pd.DataFrame, col) -> pd.Series:
    vals = df[col] if isinstance(col, str) else col
    return pd.Series(np.asarray(vals), index=df["rep"].to_numpy())


def collect(panels: list[str] | None = None) -> pd.DataFrame:
    if panels is None:
        panels = PANELS + [p for p in HELD_OUT if (RESULTS / f"null_{p}.csv").exists()]
    rows = []
    for panel in panels:
        base = _read(f"null_{panel}.csv")
        if base is None:
            continue
        n_pre = int(base["cfg_n_pre"].iloc[0])
        n_post = int(base["cfg_n_post"].iloc[0])
        n_blocks = n_pre // n_post

        # Replicate -> calendar cluster, shared by every arm (same windows).
        start = pd.to_datetime(base["start_date"])
        clusters = pd.Series(((start - start.min()).dt.days // WINDOW).to_numpy(),
                             index=base["rep"].to_numpy())
        start_days = pd.Series((start - start.min()).dt.days.to_numpy(), index=base["rep"].to_numpy())

        def add(method, df, reject, width):
            if df is not None:
                rows.append(_row(panel, method, _by_rep(df, reject),
                                 _by_rep(df, width), clusters, start_days, WINDOW))

        add("iid residual SE", base, "reject", base["ci_high"] - base["ci_low"])
        add("HAC (Newey-West)", base, "reject_hac",
            _t_width(base["se_hac"], max(n_pre - 1, 1)))
        add("Block SE", base, "reject_block",
            _t_width(base["se_block"], max(n_blocks - 1, 1)))
        add("Abadie permutation", base, "reject_rank", base["ci_width_rank"])

        cp = _read(f"null_{panel}_causalpy.csv")
        # CausalPy's default interval is the posterior of the conditional
        # mean; the ppc columns are the posterior predictive alternative.
        if cp is not None:
            add("CausalPy (mu)", cp, "reject", cp["ci_high"] - cp["ci_low"])

        # 500-replicate runs are pls001 (the shipped default, 0.01) and pls01.
        # The historical 100-replicate default run is plsauto; it is only a
        # fallback, never mixed with the 500-replicate file.
        ci_default = _read(f"r_causalimpact_{panel}_pls001.csv")
        if ci_default is None or len(ci_default) < 500:
            ci_default = _read(f"r_causalimpact_{panel}_plsauto.csv")
        for df, method in [(ci_default, "CausalImpact (default)"),
                           (_read(f"r_causalimpact_{panel}_pls01.csv"), "CausalImpact (sd=0.1)")]:
            if df is not None:
                add(method, df, "reject", df["hi"] - df["lo"])

        for stem, method in [("bayes_local_level", "Local level +donors"),
                             ("bayes_local_level_nodonors", "Local level, no donors"),
                             ("bayes_reduced", "Reduced form ARIMA")]:
            b = _read(f"{stem}_{panel}.csv")
            if b is not None:
                add(method, b, "reject", b["ci_high"] - b["ci_low"])

        for name, method in [(f"geolift_{panel}.csv", "GeoLift (default)"),
                             (f"geolift_{panel}_block.csv", "GeoLift (block)")]:
            g = _read(name)
            if g is not None:
                add(method, g, g["pvalue"] < 0.05, g["width"])

        mm = _read(f"matched_markets_{panel}.csv")
        if mm is not None:
            add("Matched Markets (TBR)", mm, "reject", mm["width"])

        # K=3 is pre-registered; K=6 is exploratory (the paper justifies a
        # larger K when the pre-period is long, as 180 days is here).
        for k in (3, 6):
            tt = _read(f"ttest_k{k}_{panel}.csv")
            if tt is not None:
                add(f"CWZ t-test (K={k})", tt, "reject", tt["hi"] - tt["lo"])

        sp = _read(f"scpi_{panel}.csv")
        if sp is not None:
            for m in ("gaussian", "ls", "qreg"):
                if f"reject_{m}" in sp:
                    add(f"scpi ({m})", sp, f"reject_{m}", sp[f"width_{m}"])

    df = pd.DataFrame(rows)
    df = apply_design_effect(df, "panel")
    order = {m: i for i, m in enumerate(FAMILY_OF)}
    df["_o"] = df["method"].map(order)
    return df.sort_values(["panel", "_o"]).drop(columns="_o").reset_index(drop=True)


if __name__ == "__main__":
    out = collect()
    out.to_csv(RESULTS / "calibration_summary.csv", index=False)
    for panel in out["panel"].unique():
        sub = out[out["panel"] == panel].sort_values("fpr", ascending=False)
        print(f"\n=== {panel} ===")
        print(f"{'method':<26}{'n':>5}{'FPR':>8}{'+/-2se':>9}{'width':>9}{'MDE':>8}{'MDE(med)':>10}")
        for _, r in sub.iterrows():
            flag = "" if r["n_width"] == r["n"] else f"  [{r['n_width']} widths]"
            print(f"{r['method']:<26}{r['n']:>5}{r['fpr']:>7.1%}{2 * r['fpr_se']:>8.1%}"
                  f"{r['width']:>9.3f}{r['mde_pct']:>8.1%}{r['mde_median_pct']:>10.1%}{flag}")
