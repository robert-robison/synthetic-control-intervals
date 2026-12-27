"""Panel fingerprint: the statistical properties we will regress outcomes on.

Data-only metrics live here. Two further fingerprint entries -- pre-period gap
AR(1) and the tail ratio of placebo effects -- are properties of the placebo
distribution, so they are computed by the harness and merged in by the runner.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scpanel.panel import Panel


def deseasonalized_logs(wide: pd.DataFrame) -> pd.DataFrame:
    """log outcome with the unit-specific day-of-week mean removed."""
    logs = np.log(wide.mask(wide <= 0))
    dow = logs.index.dayofweek
    out = logs.copy()
    for d in range(7):
        m = dow == d
        if m.sum() == 0:
            continue
        out.loc[m] = logs.loc[m] - logs.loc[m].mean()
    return out


def mean_pairwise_corr(resid: pd.DataFrame) -> float:
    c = resid.corr(min_periods=30).to_numpy()
    iu = np.triu_indices_from(c, k=1)
    v = c[iu]
    return float(np.nanmean(v))


def pc1_share(resid: pd.DataFrame) -> float:
    """Variance share of the first principal component of standardized series."""
    x = resid.dropna(how="any")
    if x.shape[0] < 10:
        x = resid.fillna(0.0)
    z = (x - x.mean()) / x.std(ddof=1).replace(0, np.nan)
    z = z.dropna(axis=1, how="any").to_numpy()
    if z.shape[1] < 2:
        return np.nan
    sv = np.linalg.svd(z, compute_uv=False)
    var = sv**2
    return float(var[0] / var.sum())


def variance_ratio(wide: pd.DataFrame, horizon: int = 28) -> float:
    """Variance of `horizon`-day block means, scaled so white noise gives 1.

    The honest persistence measure. Lag-1 autocorrelation ranks panels correctly
    but understates the magnitude ~3x, because the component that matters is
    small at every individual lag and never decays -- exactly what a lag-1
    statistic cannot see. Any stationary ARMA converges to a constant here; a
    ratio that keeps climbing with the horizon is a random-walk component.
    """
    resid = deseasonalized_logs(wide).dropna(axis=1, how="any")
    out = []
    for col in resid.columns:
        x = resid[col].to_numpy()
        n_blocks = x.size // horizon
        if n_blocks < 3:
            continue
        means = x[: n_blocks * horizon].reshape(n_blocks, horizon).mean(axis=1)
        var = x.var(ddof=1)
        if var > 0:
            out.append(horizon * means.var(ddof=1) / var)
    return float(np.mean(out)) if out else np.nan


def panel_fingerprint(panel: Panel) -> dict:
    wide = panel.wide
    resid = deseasonalized_logs(wide)
    level = np.log(wide.mean())
    return {
        "panel": panel.name,
        "n_units": panel.n_units,
        "n_periods": panel.n_periods,
        "mean_pairwise_corr": mean_pairwise_corr(resid),
        "pc1_share": pc1_share(resid),
        "size_dispersion": float(level.std(ddof=1)),
        "unit_noise_sd": float(resid.std(ddof=1).mean()),
        "variance_ratio_28": variance_ratio(wide, 28),
    }


def placebo_fingerprint(results: pd.DataFrame) -> dict:
    """Fingerprint entries that are properties of the placebo distribution."""
    eff = results["effect_pct"].abs().dropna().to_numpy()
    p50 = float(np.percentile(eff, 50)) if eff.size else np.nan
    p99 = float(np.percentile(eff, 99)) if eff.size else np.nan
    return {
        "pre_gap_ar1": float(results["gap_ar1"].mean()),
        "post_gap_ar1": float(results["post_gap_ar1"].mean()),
        "ar1_whitening": float(
            results["post_gap_ar1"].mean() - results["gap_ar1"].mean()
        ),
        "tail_ratio_p99_p50": float(p99 / p50) if p50 else np.nan,
        "p90_abs_effect_pct": float(np.percentile(eff, 90)) if eff.size else np.nan,
    }
