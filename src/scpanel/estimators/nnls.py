"""Simplex-NNLS synthetic control with an iid pre-period-fit interval.

This is a deliberately naive BASELINE, not anyone's shipped default. Every SCM
package checked -- Synth, tidysynth, pysyncon, augsynth (and so GeoLift) --
defaults to permutation or conformal inference instead, following Abadie's
advice against sampling-based inference here. It is included because it
isolates the iid assumption that the HAC, block and backtest SEs below then
relax one at a time. Do not describe it as standard practice.

    w   = argmin ||y_pre - D_pre w||^2   s.t.  w >= 0, sum(w) = 1
    ATT = mean(y_post - D_post w)
    SE  = sd(pre-period gap) / sqrt(n_post)

The SE is derived entirely from in-sample fit. That is the assumption Phase 3
replaces with held-out backtest error.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls
from scipy import stats


@dataclass
class SCFit:
    weights: np.ndarray
    att: float
    se: float
    se_block: float
    reject_block: bool
    tstat: float
    pvalue: float
    reject: bool
    ci_low: float
    ci_high: float
    pre_gap: np.ndarray
    post_gap: np.ndarray
    pre_rmse: float
    post_rmse: float
    gap_ar1: float
    post_gap_ar1: float
    n_active: int

    # Bayesian arm only. Both interval flavours come out of one posterior, so
    # they are a paired comparison on identical draws rather than two runs.
    # SimplexSC leaves these unset.
    se_hac: float = np.nan
    reject_hac: bool = False
    se_backtest: float = np.nan
    reject_backtest: bool = False
    pvalue_conformal: float = np.nan
    reject_conformal: bool = False
    ci_low_conformal: float = np.nan
    ci_high_conformal: float = np.nan
    se_ppc: float = np.nan
    ci_low_ppc: float = np.nan
    ci_high_ppc: float = np.nan
    pvalue_ppc: float = np.nan
    reject_ppc: bool = False

    # Sampler health, recorded per replicate so a headline rejection rate can be
    # re-checked on the subset of fits that actually converged. Diagnostics are
    # on the ATT, not on the donor weights: with correlated donors the weights
    # sit on a ridge and are near-unidentified, while the ATT depends only on
    # the fitted combination.
    mcmc_divergences: float = np.nan
    mcmc_att_rhat: float = np.nan
    mcmc_att_ess: float = np.nan

    # Per-day counterfactual band over the post window, for plotting. The mean
    # path is already recoverable as y_post - post_gap; these carry the spread.
    cf_post_lo: np.ndarray | None = None
    cf_post_hi: np.ndarray | None = None

    # State-space arms only. A local level model is ETS(A,N,N) -- simple
    # exponential smoothing -- and its steady-state Kalman gain is the smoothing
    # constant alpha, so this reports sigma_level on an interpretable scale:
    # alpha -> 0 is a level that barely moves, alpha -> 1 follows the data.
    smoothing_alpha: float = np.nan

    @property
    def rmspe_ratio(self) -> float:
        """Abadie's test statistic: post fit degradation relative to pre fit."""
        if self.pre_rmse <= 0:
            return np.inf
        return self.post_rmse / self.pre_rmse


def _block_se(pre_gap: np.ndarray, n_post: int) -> tuple[float, int]:
    """SE of an n_post-day mean, estimated from non-overlapping pre-period blocks.

    Unlike sd(gap)/sqrt(n_post) this makes no white-noise assumption, so it
    absorbs any low-frequency drift already visible in the pre-period. It still
    conditions on the fitted weights, so it cannot see pre-vs-post
    generalization error -- that gap is what Phase 3 targets.
    """
    n_blocks = pre_gap.size // n_post
    if n_blocks < 3:
        return np.nan, n_blocks
    trimmed = pre_gap[pre_gap.size - n_blocks * n_post :]
    means = trimmed.reshape(n_blocks, n_post).mean(axis=1)
    return float(np.std(means, ddof=1)), n_blocks


def att_diagnostics(
    att_draws: np.ndarray, n_chains: int, n_draws: int
) -> tuple[float, float]:
    """r-hat and ESS for the ATT itself.

    Diagnostics on variance parameters mislead badly here. On EIA-930 sigma_level
    reaches r-hat 1.39 with an ESS of 5 while the ATT on the same fit is at 1.007
    and 432, because the forecast integrates over sigma_level. The reported
    quantity is the one that has to converge, so it is the one measured.
    """
    import arviz as az  # noqa: PLC0415 -- ships with the MCMC extra
    import xarray as xr  # noqa: PLC0415

    if att_draws.size != n_chains * n_draws:
        return np.nan, np.nan
    ds = xr.Dataset(
        {"att": (("chain", "draw"), np.asarray(att_draws).reshape(n_chains, n_draws))}
    )
    try:
        rhat = float(az.rhat(ds).att)
    except Exception:  # a single chain leaves r-hat undefined
        rhat = np.nan
    return rhat, float(az.ess(ds).att)


def _hac_se(pre_gap: np.ndarray, n_post: int, max_lag: int | None = None) -> float:
    """Newey-West style SE of an n_post-day mean, from the pre-period gap.

    Var(mean of h) = (gamma0/h) * [1 + 2 * sum_k (1 - k/h) rho_k], which is exact
    given the autocorrelations rather than an approximation. This is the textbook
    correction for exactly the failure the standard recipe has: sd(gap)/sqrt(h)
    is the h -> independent case, rho_k = 0.

    It is still a function of the in-sample residual, and weight fitting whitens
    that residual, so it can only recover the persistence still visible after the
    fit -- not the pre-vs-post generalization error.
    """
    x = np.asarray(pre_gap, float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3 or n_post < 2:
        return np.nan
    x = x - x.mean()
    gamma0 = float(x @ x) / n
    if gamma0 <= 0:
        return np.nan
    lag = min(n_post - 1, n - 2) if max_lag is None else min(max_lag, n - 2)
    vif = 1.0
    for k in range(1, lag + 1):
        rho_k = float(x[:-k] @ x[k:]) / (n * gamma0)
        vif += 2.0 * (1.0 - k / n_post) * rho_k
    vif = max(vif, 1e-6)  # a noisy tail can drive the sum negative
    return float(np.sqrt(gamma0 * vif / n_post))


def _backtest_se(
    y_pre: np.ndarray, d_pre: np.ndarray, n_post: int,
    n_origins: int = 8, min_train: int = 80,
) -> float:
    """SD of held-out n_post-day mean gaps, from rolling-origin refits.

    Every in-sample correction (block, HAC) hits the same ceiling: the weights
    were chosen to minimise the very residual being measured, and they absorb the
    low-frequency component preferentially -- which is the part that survives
    averaging. Across the three headline panels the in-sample residual contains
    only 1.5-2.5x of a 3.6-6.5x problem.

    This measures the missing quantity directly instead of modelling it. Refit on
    days [0, t), predict the next n_post days with weights that never saw them,
    and take the spread of those held-out means. It assumes nothing about the
    dependence structure, because it never looks at one.
    """
    y_pre = np.asarray(y_pre, float)
    d_pre = np.asarray(d_pre, float)
    n = y_pre.size
    last = n - n_post
    if last <= min_train:
        return np.nan
    origins = np.unique(np.linspace(min_train, last, n_origins).astype(int))
    if origins.size < 3:
        return np.nan
    means = []
    for t in origins:
        w = solve_simplex(y_pre[:t], d_pre[:t])
        gap = y_pre[t : t + n_post] - d_pre[t : t + n_post] @ w
        means.append(float(gap.mean()))
    return float(np.std(means, ddof=1))


def _conformal_pvalue(
    pre_gap: np.ndarray, post_gap: np.ndarray, tau: float = 0.0
) -> float:
    """Chernozhukov-Wuthrich-Zhu conformal p-value for H0: effect = tau.

    This is GeoLift's default inference procedure. Unlike the Abadie permutation
    test, which permutes *units* (each donor stands in as pseudo-treated), this
    permutes *time*: the post-period block is slid to every other position in the
    window and the test statistic recomputed. Its validity rests on the residuals
    being approximately exchangeable across time rather than across units, which
    is a different -- and for a single treated unit, often more plausible --
    assumption.

    Under H0 the post-period residuals have tau removed, so the observed block
    should look like any other block of the same length.
    """
    u = np.concatenate([np.asarray(pre_gap, float),
                        np.asarray(post_gap, float) - tau])
    n_post = np.size(post_gap)
    n = u.size
    if n_post < 1 or n < 2 * n_post:
        return np.nan
    # GeoLift's two-sided statistic, via augsynth: sum(abs(x)) over the block.
    # (augsynth's compute_permute_pval fits once, then circularly shifts the
    # residual vector and re-evaluates on the post slice -- reproduced here.)
    stat = lambda block: float(np.sum(np.abs(block)))
    obs = stat(u[n - n_post :])
    uu = np.concatenate([u, u[: n_post - 1]]) if n_post > 1 else u
    perms = np.array([stat(uu[i : i + n_post]) for i in range(n)])
    return float((1.0 + np.sum(perms >= obs)) / (1.0 + n))


def _conformal_interval(
    pre_gap: np.ndarray, post_gap: np.ndarray, alpha: float, n_grid: int = 120
) -> tuple[float, float]:
    """Invert the conformal test over a grid to get an interval."""
    g = np.asarray(post_gap, float)
    spread = float(np.std(np.concatenate([np.asarray(pre_gap, float), g]), ddof=1))
    centre = float(g.mean())
    grid = np.linspace(centre - 6 * spread, centre + 6 * spread, n_grid)
    keep = [t for t in grid if _conformal_pvalue(pre_gap, g, t) >= alpha]
    if not keep:
        return np.nan, np.nan
    return float(min(keep)), float(max(keep))


def _ar1(x: np.ndarray) -> float:
    """Lag-1 autocorrelation of a gap series."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return np.nan
    x = x - x.mean()
    denom = float(x @ x)
    if denom <= 0:
        return np.nan
    return float(x[:-1] @ x[1:] / denom)


def solve_simplex(
    y_pre: np.ndarray, d_pre: np.ndarray, sum_penalty: float = 1e4
) -> np.ndarray:
    """Non-negative weights summing to one, via NNLS with a penalised sum row.

    The sum-to-one constraint is enforced by appending a heavily weighted row
    [M, ..., M] = M. `sum_penalty` is scaled by the outcome level so it stays a
    hard constraint regardless of units.
    """
    y_pre = np.asarray(y_pre, dtype=float)
    d_pre = np.asarray(d_pre, dtype=float)
    scale = float(np.mean(np.abs(y_pre))) or 1.0
    m = sum_penalty * scale
    a = np.vstack([d_pre, np.full((1, d_pre.shape[1]), m)])
    b = np.concatenate([y_pre, [m]])
    w, _ = nnls(a, b, maxiter=10 * d_pre.shape[1] + 200)
    total = w.sum()
    return w / total if total > 0 else np.full(d_pre.shape[1], 1.0 / d_pre.shape[1])


class SimplexSC:
    """Classic synthetic control with pre-period-residual standard errors."""

    def __init__(self, alpha: float = 0.05, ddof_from_pre: bool = True):
        self.alpha = alpha
        self.ddof_from_pre = ddof_from_pre

    def fit(
        self,
        y_pre: np.ndarray,
        d_pre: np.ndarray,
        y_post: np.ndarray,
        d_post: np.ndarray,
        dow_pre: np.ndarray | None = None,
        dow_post: np.ndarray | None = None,
    ) -> SCFit:
        w = solve_simplex(y_pre, d_pre)
        pre_gap = np.asarray(y_pre, float) - d_pre @ w
        post_gap = np.asarray(y_post, float) - d_post @ w

        n_post = post_gap.size
        n_pre = pre_gap.size
        att = float(post_gap.mean())

        # The SE that this whole study is about: spread of the in-sample
        # residuals, divided by sqrt(post length). No accounting for the fact
        # that w was chosen to make those residuals small.
        sigma = float(np.std(pre_gap, ddof=1)) if n_pre > 1 else np.nan
        se = sigma / np.sqrt(n_post)

        if not np.isfinite(se) or se <= 0:
            tstat = np.nan
            pvalue = np.nan
            crit = np.nan
        else:
            tstat = att / se
            df = max(n_pre - 1, 1) if self.ddof_from_pre else max(n_post - 1, 1)
            pvalue = float(2 * stats.t.sf(abs(tstat), df))
            crit = float(stats.t.ppf(1 - self.alpha / 2, df))

        se_hac = _hac_se(pre_gap, n_post)
        if np.isfinite(se_hac) and se_hac > 0:
            p_hac = float(2 * stats.t.sf(abs(att / se_hac), max(n_pre - 1, 1)))
        else:
            p_hac = np.nan

        se_bt = _backtest_se(y_pre, d_pre, n_post)
        if np.isfinite(se_bt) and se_bt > 0:
            p_bt = float(2 * stats.t.sf(abs(att / se_bt), 7))
        else:
            p_bt = np.nan

        p_conf = _conformal_pvalue(pre_gap, post_gap, 0.0)
        c_lo, c_hi = _conformal_interval(pre_gap, post_gap, self.alpha)

        se_block, n_blocks = _block_se(pre_gap, n_post)
        if np.isfinite(se_block) and se_block > 0:
            p_block = float(
                2 * stats.t.sf(abs(att / se_block), max(n_blocks - 1, 1))
            )
        else:
            p_block = np.nan

        return SCFit(
            weights=w,
            att=att,
            se=se,
            se_block=float(se_block),
            reject_block=bool(np.isfinite(p_block) and p_block < self.alpha),
            se_hac=float(se_hac),
            reject_hac=bool(np.isfinite(p_hac) and p_hac < self.alpha),
            se_backtest=float(se_bt),
            reject_backtest=bool(np.isfinite(p_bt) and p_bt < self.alpha),
            pvalue_conformal=float(p_conf),
            reject_conformal=bool(np.isfinite(p_conf) and p_conf < self.alpha),
            ci_low_conformal=c_lo,
            ci_high_conformal=c_hi,
            tstat=float(tstat),
            pvalue=float(pvalue),
            reject=bool(np.isfinite(pvalue) and pvalue < self.alpha),
            ci_low=att - crit * se,
            ci_high=att + crit * se,
            pre_gap=pre_gap,
            post_gap=post_gap,
            pre_rmse=float(np.sqrt(np.mean(pre_gap**2))),
            post_rmse=float(np.sqrt(np.mean(post_gap**2))),
            gap_ar1=_ar1(pre_gap),
            post_gap_ar1=_ar1(post_gap),
            n_active=int((w > 1e-6).sum()),
            cf_post_lo=(d_post @ w) - crit * sigma,
            cf_post_hi=(d_post @ w) + crit * sigma,
        )
