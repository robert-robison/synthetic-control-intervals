"""Placebo / injection harness.

One replicate = a random treated unit, a random window, a random donor pool, and
an optional injected multiplicative effect. With tau=0 (the null arm) every
rejection is a false positive, so the rejection rate *is* the false positive
rate at the nominal level.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from scpanel.estimators import SimplexSC
from scpanel.panel import Panel


@dataclass(frozen=True)
class PlaceboConfig:
    n_pre: int = 180
    n_post: int = 28
    n_donors: int = 30
    n_treated: int = 1
    scale: str = "log"  # "log" (multiplicative) or "level"
    tau: float = 0.0  # multiplicative effect, e.g. 0.05 = +5%
    effect_shape: str = "step"  # "step" or "ramp"
    tau_het_sd: float = 0.0  # across-geo heterogeneity in tau (Phase 2)
    n_reps: int = 500
    alpha: float = 0.05
    rank_inference: bool = True

    def as_dict(self) -> dict:
        return asdict(self)


def _effect_multiplier(
    cfg: PlaceboConfig, n_post: int, n_units: int, rng: np.random.Generator
) -> np.ndarray:
    """(n_post, n_units) multiplicative factor applied to treated post outcomes."""
    if cfg.effect_shape == "step":
        shape = np.ones(n_post)
    elif cfg.effect_shape == "ramp":
        shape = np.linspace(1.0 / n_post, 1.0, n_post)
    else:
        raise ValueError(f"unknown effect_shape {cfg.effect_shape!r}")
    taus = np.full(n_units, cfg.tau)
    if cfg.tau_het_sd > 0:
        taus = taus + rng.normal(0.0, cfg.tau_het_sd, size=n_units)
    return 1.0 + shape[:, None] * taus[None, :]


def _gap_variance_ratio(pre_gap: np.ndarray, horizon: int) -> float:
    """Variance of horizon-length block means, scaled so white noise gives 1."""
    x = np.asarray(pre_gap, float)
    n_blocks = x.size // horizon
    if n_blocks < 3:
        return np.nan
    means = x[x.size - n_blocks * horizon :].reshape(n_blocks, horizon).mean(axis=1)
    var = float(np.var(x, ddof=1))
    return float(horizon * np.var(means, ddof=1) / var) if var > 0 else np.nan


def _eligible(block: np.ndarray) -> np.ndarray:
    """Column mask: finite and strictly positive across the whole window."""
    return np.isfinite(block).all(axis=0) & (block > 0).all(axis=0)


def run_placebos(
    panel: Panel,
    cfg: PlaceboConfig,
    seed: int = 0,
    progress_every: int = 0,
    estimator=None,
    reps: range | None = None,
) -> pd.DataFrame:
    """Run cfg.n_reps placebo replicates. `estimator` defaults to SimplexSC;
    pass a CausalPySC instance to swap the inference procedure while holding
    the sampling of units, windows and donors fixed.

    `reps` fits only those replicate indices. Every replicate's draws are still
    made, so replicate k is the same window, treated unit and donor pool however
    the run is split -- chunks run in parallel concatenate to the full run.
    """
    rng = np.random.default_rng(seed)
    y = panel.values
    t_total, n_units = y.shape
    window = cfg.n_pre + cfg.n_post
    if window > t_total:
        raise ValueError(f"window {window} exceeds panel length {t_total}")

    est = SimplexSC(alpha=cfg.alpha) if estimator is None else estimator
    dates = panel.wide.index
    unit_ids = np.asarray(panel.wide.columns)
    rows = []
    n_fits_full = 0  # estimator fits an unsplit run would have made so far

    for rep in range(cfg.n_reps):
        start = int(rng.integers(0, t_total - window + 1))
        block = y[start : start + window, :]
        ok = np.flatnonzero(_eligible(block))
        if ok.size < cfg.n_treated + 2:
            continue

        n_tr = min(cfg.n_treated, ok.size - 2)
        treated_idx = rng.choice(ok, size=n_tr, replace=False)
        pool = np.setdiff1d(ok, treated_idx, assume_unique=False)
        n_don = int(min(cfg.n_donors, pool.size))
        donor_idx = rng.choice(pool, size=n_don, replace=False)

        tr_untreated = block[:, treated_idx]
        tr_block = tr_untreated.copy()
        mult = _effect_multiplier(cfg, cfg.n_post, n_tr, rng)
        tr_block[cfg.n_pre :, :] *= mult
        # Last RNG call for this replicate is above; skipping after it keeps
        # every later replicate's draws identical.
        if reps is not None and rep not in reps:
            n_fits_full += 1
            continue
        # MCMC estimators seed their forecast draws from a count of fits made.
        # Set it to what an unsplit run would have reached, so a chunk that
        # starts at replicate 350 does not reuse replicate 0's draws. Only one
        # fit per replicate is counted, so this holds without rank inference.
        if reps is not None and hasattr(est, "_n_fits") and not cfg.rank_inference:
            est._n_fits = n_fits_full
        n_fits_full += 1

        # Multiple treated geos are combined into one composite series by their
        # geometric mean -- the average of their logs. A sum would sit near
        # log(n_tr) above every donor, and even an arithmetic mean sits above
        # them by Jensen's inequality (about sigma^2/2 * (1 - 1/n_tr) on logs):
        # both put the composite outside the convex hull of the donors, where an
        # estimator without an intercept (simplex SC, CausalPy) reads the level
        # gap as an effect. With one treated unit the composite is the unit
        # itself, so nothing else changes.
        donors = block[:, donor_idx]
        if cfg.scale == "log":
            treated_s, donors_s = np.log(tr_block).mean(axis=1), np.log(donors)
        elif cfg.scale == "level":
            treated_s = tr_block[:, 0] if n_tr == 1 else np.exp(np.log(tr_block).mean(axis=1))
            donors_s = donors
        else:
            raise ValueError(f"unknown scale {cfg.scale!r}")

        # Real calendar weekday, not row position: panels that drop closure days
        # (Christmas) have a non-contiguous index, and a seasonal basis keyed to
        # row position silently de-phases after the gap.
        dow = dates[start : start + window].dayofweek.to_numpy()
        fit = est.fit(
            treated_s[: cfg.n_pre],
            donors_s[: cfg.n_pre],
            treated_s[cfg.n_pre :],
            donors_s[cfg.n_pre :],
            dow_pre=dow[: cfg.n_pre],
            dow_post=dow[cfg.n_pre :],
        )

        # The realized ATT: what the injection actually did to the aggregate
        # treated series, on the estimator's own scale. Computed rather than
        # assumed, because aggregating several treated units or a ramped or
        # heterogeneous effect makes it differ from tau.
        # Same geometric-mean composite as the estimator sees.
        log_on = np.log(tr_block[cfg.n_pre :, :]).mean(axis=1)
        log_off = np.log(tr_untreated[cfg.n_pre :, :]).mean(axis=1)
        if cfg.scale == "log":
            att_true = float(np.mean(log_on - log_off))
        else:
            att_true = float(np.mean(np.exp(log_on) - np.exp(log_off)))

        if cfg.scale == "log":
            effect_pct = 100.0 * np.expm1(fit.att)
        else:
            # Recover the counterfactual from the gap rather than from
            # donors @ weights: an estimator's weights need not index the donor
            # pool at all (a donor-free model's design is a seasonal basis).
            base = float(np.mean(treated_s[cfg.n_pre :] - fit.post_gap))
            effect_pct = 100.0 * fit.att / base if base else np.nan

        row = {
            "rep": rep,
            "start_date": dates[start],
            "treatment_date": dates[start + cfg.n_pre],
            "treated_units": "|".join(map(str, unit_ids[treated_idx])),
            "n_donors_used": n_don,
            "att": fit.att,
            "att_true": att_true,
            "covers_true": bool(fit.ci_low <= att_true <= fit.ci_high),
            "att_error": float(fit.att - att_true),
            "se": fit.se,
            "se_block": fit.se_block,
            "se_hac": fit.se_hac,
            "reject_hac": fit.reject_hac,
            "se_backtest": fit.se_backtest,
            "reject_backtest": fit.reject_backtest,
            "pvalue_conformal": fit.pvalue_conformal,
            "reject_conformal": fit.reject_conformal,
            "ci_low_conformal": fit.ci_low_conformal,
            "ci_high_conformal": fit.ci_high_conformal,
            "tstat": fit.tstat,
            "pvalue": fit.pvalue,
            "reject": fit.reject,
            "reject_block": fit.reject_block,
            "effect_pct": effect_pct,
            "ci_low": fit.ci_low,
            "ci_high": fit.ci_high,
            "pre_rmse": fit.pre_rmse,
            "post_rmse": fit.post_rmse,
            "pre_sd": float(np.std(treated_s[: cfg.n_pre], ddof=1)),
            "gap_ar1": fit.gap_ar1,
            # Variance ratio of the fitted gap at the post-period horizon,
            # measured on the same object as gap_ar1 so the two are comparable.
            "gap_vr": _gap_variance_ratio(fit.pre_gap, cfg.n_post),
            "post_gap_ar1": fit.post_gap_ar1,
            "n_active_donors": fit.n_active,
            "rmspe_ratio": fit.rmspe_ratio,
        }
        # Tightness of the in-sample fit: the quantity the hypothesis says drives
        # SE shrinkage, hence false positives.
        row["fit_ratio"] = row["pre_rmse"] / row["pre_sd"] if row["pre_sd"] else np.nan

        # Bayesian arm only: the posterior-predictive interval alongside the
        # conditional-mean one. Absent for SimplexSC, so the NNLS csv is unchanged.
        if np.isfinite(fit.se_ppc):
            row.update({
                "se_ppc": fit.se_ppc,
                "ci_low_ppc": fit.ci_low_ppc,
                "ci_high_ppc": fit.ci_high_ppc,
                "pvalue_ppc": fit.pvalue_ppc,
                "reject_ppc": fit.reject_ppc,
            })

        # Reported independently of the ppc interval: an MCMC-backed estimator
        # may have sampler diagnostics without offering two interval flavours.
        if np.isfinite(fit.smoothing_alpha):
            row["smoothing_alpha"] = fit.smoothing_alpha

        if np.isfinite(fit.mcmc_divergences):
            row.update({
                "mcmc_divergences": fit.mcmc_divergences,
                "mcmc_att_rhat": fit.mcmc_att_rhat,
                "mcmc_att_ess": fit.mcmc_att_ess,
            })

        if cfg.rank_inference and n_don >= 4:
            row.update(
                _rank_test(est, donors_s, donor_idx, cfg, fit.rmspe_ratio, fit=fit)
            )

        rows.append(row)
        if progress_every and (rep + 1) % progress_every == 0:
            print(f"    rep {rep+1}/{cfg.n_reps}", flush=True)

    out = pd.DataFrame(rows)
    for k, v in cfg.as_dict().items():
        out[f"cfg_{k}"] = v
    out["panel"] = panel.name
    out["estimator"] = type(est).__name__
    out["seed"] = seed
    return out


def _rank_test(est, donors_s, donor_idx, cfg, treated_ratio, fit=None) -> dict:
    """Abadie permutation test: rank the treated post/pre RMSPE ratio among the
    same statistic computed with each donor standing in as pseudo-treated.

    Also inverts the test to a confidence interval when the treated fit is
    supplied. Inversion is free here: weights are fitted on the pre-period, so a
    candidate effect tau shifts only the treated post-period, leaving the
    weights, the pre-period RMSE and every donor ratio untouched. Since

        mean((g - tau)^2) = var(g) + (mean(g) - tau)^2

    the acceptance set is an interval with a closed form -- no refits, no grid.
    This is the test-inversion construction of Chernozhukov et al. (2021),
    restricted to the sharp null of a constant effect over the post window.
    """
    ratios = []
    for j in range(donors_s.shape[1]):
        others = np.delete(np.arange(donors_s.shape[1]), j)
        pf = est.fit(
            donors_s[: cfg.n_pre, j],
            donors_s[: cfg.n_pre, others],
            donors_s[cfg.n_pre :, j],
            donors_s[cfg.n_pre :, others],
        )
        ratios.append(pf.rmspe_ratio)
    ratios = np.asarray(ratios)
    finite = ratios[np.isfinite(ratios)]
    n = finite.size
    if n == 0 or not np.isfinite(treated_ratio):
        return {"pvalue_rank": np.nan, "reject_rank": False}
    p = (1.0 + float((finite >= treated_ratio).sum())) / (1.0 + n)
    out = {"pvalue_rank": p, "reject_rank": bool(p < cfg.alpha)}

    if fit is not None and np.isfinite(fit.pre_rmse) and fit.pre_rmse > 0:
        # Not rejecting needs at least k donor ratios at or above the treated
        # one, so the critical value is the k-th largest donor ratio.
        k = max(1, int(np.ceil(cfg.alpha * (1.0 + n) - 1.0)))
        if k <= n:
            crit = float(np.sort(finite)[-k])
            g = np.asarray(fit.post_gap, float)
            gbar = float(g.mean())
            var_g = float(np.mean((g - gbar) ** 2))
            half2 = (crit * fit.pre_rmse) ** 2 - var_g
            half = float(np.sqrt(half2)) if half2 > 0 else 0.0
            out["ci_low_rank"] = gbar - half
            out["ci_high_rank"] = gbar + half
            out["ci_width_rank"] = 2.0 * half
    return out


def _rmspe_ratio(y: np.ndarray, d: np.ndarray, n_pre: int) -> tuple[float, float, np.ndarray]:
    """Simplex SC fit on the pre-period only; returns (post/pre RMSPE ratio,
    pre RMSPE, post gap). The light path of SimplexSC.fit, for placebo loops."""
    from scpanel.estimators.nnls import solve_simplex

    w = solve_simplex(y[:n_pre], d[:n_pre])
    gap = y - d @ w
    pre = float(np.sqrt(np.mean(gap[:n_pre] ** 2)))
    post = float(np.sqrt(np.mean(gap[n_pre:] ** 2)))
    return (post / pre if pre > 0 else np.inf), pre, gap[n_pre:]


def group_rank_test(
    units_s: np.ndarray, treated_cols: np.ndarray, n_pre: int, alpha: float,
    rng: np.random.Generator, n_groups: int = 200,
) -> dict:
    """Abadie permutation for a treated *group*: placebo groups of the same size.

    With several treated units averaged into one composite, single-donor
    placebos compare an average against individual units. Averaging cancels
    idiosyncratic noise but not drift, so the composite's post/pre ratio runs
    systematically above the donors' and the test over-rejects. Following
    Cavallo, Galiani, Noy & Pantano (2013), the reference distribution here
    comes from placebo groups of the same size: random subsets of the pooled
    treated and donor units, each combined the same way (mean of logs) and fit
    from the units left over -- the same number of donors the real composite
    gets.

    `units_s` holds every pooled unit on the estimator's scale (T x N),
    `treated_cols` indexes the real treated units within it. `rng` must be a
    generator of its own: drawing from the harness RNG would shift every later
    replicate's window.
    """
    n_units = units_s.shape[1]
    g = treated_cols.size
    rest = np.setdiff1d(np.arange(n_units), treated_cols)
    obs_ratio, obs_pre, obs_post_gap = _rmspe_ratio(
        units_s[:, treated_cols].mean(axis=1), units_s[:, rest], n_pre
    )
    ratios = []
    for _ in range(n_groups):
        grp = rng.choice(n_units, size=g, replace=False)
        others = np.setdiff1d(np.arange(n_units), grp)
        ratios.append(_rmspe_ratio(units_s[:, grp].mean(axis=1), units_s[:, others], n_pre)[0])
    ratios = np.asarray(ratios)
    ratios = ratios[np.isfinite(ratios)]
    n = ratios.size
    p = (1.0 + float((ratios >= obs_ratio).sum())) / (1.0 + n)
    out = {"pvalue_rank_group": p, "reject_rank_group": bool(p < alpha),
           "rmspe_ratio_group": obs_ratio}
    # Same closed-form inversion as _rank_test.
    k = max(1, int(np.ceil(alpha * (1.0 + n) - 1.0)))
    if k <= n and obs_pre > 0:
        crit = float(np.sort(ratios)[-k])
        gbar = float(obs_post_gap.mean())
        var_g = float(np.mean((obs_post_gap - gbar) ** 2))
        half2 = (crit * obs_pre) ** 2 - var_g
        out["ci_width_rank_group"] = 2.0 * float(np.sqrt(half2)) if half2 > 0 else 0.0
    return out
