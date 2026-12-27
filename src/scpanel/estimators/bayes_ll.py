"""Local-level (structural time series) counterfactual, with or without donors.

The AR(1) estimator in `bayes_ar` pairs donors with a stationary error process.
That is the wrong opponent for a donor-free arm: a fixed linear trend
extrapolated 28 days is both rigid and overconfident, so "donors win" would be
uninformative about donors.

This is the fair baseline -- the structure CausalImpact uses. The level is a
random walk rather than a deterministic trend, so h-step forecast variance grows
like h * sigma_level^2 instead of staying flat, which is the honest way to be
uncertain about where a series drifts to.

Toggling `use_donors` holds the state structure, the priors and the predictive
interval fixed and swaps only whether donors enter the mean. Donors then earn
their keep in exactly one way: by explaining movement that would otherwise have
to be absorbed by the random walk, shrinking sigma_level and tightening the
forecast. That makes "do donors help" a measurable quantity rather than a
comparison of two different model families.
"""
from __future__ import annotations

import numpy as np

from scpanel.estimators.nnls import SCFit, _ar1, _block_se, att_diagnostics

WEEK = 7


def _weekly_design(n: int, offset: int = 0, dow: np.ndarray | None = None) -> np.ndarray:
    """WEEK-1 dummies; the omitted day folds into the level.

    `dow` must be the real calendar weekday. Falling back to row position is
    only safe on a gap-free index: Favorita and M5 drop Christmas Day, which
    shifts the phase for the rest of the window, and 56-57% of 208-day windows
    straddle such a break.
    """
    phase = (
        np.asarray(dow, int)
        if dow is not None
        else (np.arange(offset, offset + n) % WEEK).astype(int)
    )
    return np.column_stack([(phase == k).astype(float) for k in range(1, WEEK)])


class BayesLocalLevelSC:
    """Local level + weekly seasonality, optionally plus a donor combination."""

    def __init__(
        self,
        alpha: float = 0.05,
        draws: int = 1000,
        tune: int = 1000,
        chains: int = 2,
        random_seed: int = 0,
        use_donors: bool = True,
        target_accept: float = 0.9,
        level_prior_scale: float = 0.1,
        progressbar: bool = False,
    ):
        self.alpha = alpha
        self.use_donors = use_donors
        self.random_seed = random_seed
        # sigma_level ~ HalfNormal(level_prior_scale * sd(y_pre)). At 0.1 the
        # prior mean sits at alpha ~ 0.095, i.e. heavy smoothing.
        self.level_prior_scale = level_prior_scale
        # One estimator instance serves every replicate, so a seed fixed at
        # construction would hand every replicate the identical forecast
        # innovations -- not just correlated Monte Carlo error but a systematic
        # one, since whatever the realised sample spread of that one matrix is,
        # every interval inherits it. Counting fits keeps the run reproducible
        # while giving each replicate its own draws.
        self._n_fits = 0
        self.sample_kwargs = dict(
            draws=draws, tune=tune, chains=chains, random_seed=random_seed,
            progressbar=progressbar, target_accept=target_accept,
        )

    def fit(
        self,
        y_pre: np.ndarray,
        d_pre: np.ndarray,
        y_post: np.ndarray,
        d_post: np.ndarray,
        dow_pre: np.ndarray | None = None,
        dow_post: np.ndarray | None = None,
    ) -> SCFit:
        import pymc as pm  # noqa: PLC0415

        y_pre = np.asarray(y_pre, float)
        y_post = np.asarray(y_post, float)
        n_pre, n_post = y_pre.size, y_post.size
        s_pre = _weekly_design(n_pre, 0, dow_pre)
        s_post = _weekly_design(n_post, n_pre, dow_post)
        # On weekly data every row has the same weekday, so each dummy is
        # constant: all zeros, or all ones and collinear with the level. Keep
        # only dummies that vary in the pre-period -- none, on weekly data.
        vary = s_pre.std(axis=0) > 0
        s_pre, s_post = s_pre[:, vary], s_post[:, vary]
        n_season = int(vary.sum())
        scale = float(np.std(y_pre, ddof=1)) or 1.0

        with pm.Model():
            sigma_obs = pm.HalfNormal("sigma_obs", sigma=scale)
            # The level should drift slowly relative to the noise; a tight prior
            # keeps the random walk from simply interpolating the data.
            sigma_level = pm.HalfNormal(
                "sigma_level", sigma=scale * self.level_prior_scale
            )
            if n_season:
                season = pm.Normal("season", 0.0, scale, shape=n_season)
                seasonal_pre = pm.math.dot(s_pre, season)
            else:
                seasonal_pre = 0.0

            if self.use_donors:
                beta = pm.Dirichlet("beta", a=np.ones(np.shape(d_pre)[1]))
                donor_pre = pm.math.dot(np.asarray(d_pre, float), beta)
                # Donors carry the level, so the walk starts at zero and only
                # absorbs what they leave behind.
                init_mu = 0.0
            else:
                donor_pre = 0.0
                init_mu = float(y_pre[0])

            # Non-centred: sampling standard-normal innovations and scaling
            # them mixes far better than 180 correlated latent levels, and is
            # the difference between this being usable at 500 replicates or not.
            level0 = pm.Normal("level0", mu=init_mu, sigma=scale)
            z = pm.Normal("z", 0.0, 1.0, shape=n_pre)
            level = pm.Deterministic(
                "level", level0 + sigma_level * pm.math.cumsum(z)
            )
            mu = level + seasonal_pre + donor_pre
            pm.Normal("y", mu=mu, sigma=sigma_obs, observed=y_pre)
            idata = pm.sample(**self.sample_kwargs)

        post = idata.posterior
        n_draws_of = lambda p: int(p.sizes["chain"] * p.sizes["draw"])
        take = lambda v: post[v].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
        lvl = take("level")            # (draws, n_pre)
        # (draws, n_season); zero columns when there is no seasonal term.
        seas = take("season") if n_season else np.zeros((n_draws_of(post), 0))
        s_obs = take("sigma_obs").ravel()
        s_lvl = take("sigma_level").ravel()
        n_draws = lvl.shape[0]

        if self.use_donors:
            b = take("beta")
            donor_pre_d = b @ np.asarray(d_pre, float).T
            donor_post_d = b @ np.asarray(d_post, float).T
            w = b.mean(axis=0)
        else:
            donor_pre_d = np.zeros((n_draws, n_pre))
            donor_post_d = np.zeros((n_draws, n_post))
            w = seas.mean(axis=0)

        # Forecast: the level random-walks forward, so uncertainty accumulates
        # with the horizon. Observation noise is added per day, then averaged.
        rng = np.random.default_rng(self.random_seed + self._n_fits)
        self._n_fits += 1
        steps = rng.normal(0.0, 1.0, size=(n_draws, n_post)) * s_lvl[:, None]
        level_fc = lvl[:, -1][:, None] + np.cumsum(steps, axis=1)
        obs_noise = rng.normal(0.0, 1.0, size=(n_draws, n_post)) * s_obs[:, None]
        cf = level_fc + (seas @ s_post.T) + donor_post_d + obs_noise

        # Steady-state Kalman gain of the local level model, i.e. the ETS(A,N,N)
        # smoothing constant, reported per draw and averaged.
        q = (s_lvl / np.where(s_obs > 0, s_obs, np.nan)) ** 2
        alpha = float(np.nanmean((-q + np.sqrt(q * q + 4.0 * q)) / 2.0))

        att_draws = float(np.mean(y_post)) - cf.mean(axis=1)
        rhat, ess = att_diagnostics(
            att_draws, int(post.sizes["chain"]), int(post.sizes["draw"])
        )
        att = float(att_draws.mean())
        se = float(att_draws.std(ddof=1))
        lo, hi = np.percentile(
            att_draws, [100 * self.alpha / 2, 100 * (1 - self.alpha / 2)]
        )

        fitted_pre = lvl.mean(axis=0) + s_pre @ seas.mean(axis=0) + donor_pre_d.mean(axis=0)
        pre_gap = y_pre - fitted_pre
        post_gap = y_post - cf.mean(axis=0)
        se_block, _ = _block_se(pre_gap, n_post)

        return SCFit(
            weights=w, att=att, se=se, se_block=float(se_block), reject_block=False,
            tstat=att / se if se > 0 else np.nan,
            pvalue=float(2 * min((att_draws <= 0).mean(), (att_draws >= 0).mean())),
            reject=bool(lo > 0 or hi < 0),
            ci_low=float(lo), ci_high=float(hi),
            pre_gap=pre_gap, post_gap=post_gap,
            pre_rmse=float(np.sqrt(np.mean(pre_gap**2))),
            post_rmse=float(np.sqrt(np.mean(post_gap**2))),
            gap_ar1=_ar1(pre_gap), post_gap_ar1=_ar1(post_gap),
            n_active=int((w > 1e-6).sum()) if self.use_donors else w.size,
            mcmc_divergences=float(idata.sample_stats["diverging"].sum()),
            mcmc_att_rhat=rhat,
            mcmc_att_ess=ess,
            smoothing_alpha=alpha,
            cf_post_lo=np.percentile(cf, 100 * self.alpha / 2, axis=0),
            cf_post_hi=np.percentile(cf, 100 * (1 - self.alpha / 2), axis=0),
        )
