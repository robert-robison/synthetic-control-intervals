"""Reduced-form counterfactual: ARIMA(k,1,0) errors, no latent states.

A random-walk level plus an AR cycle plus noise is a natural way to say "some
movement is permanent and some is temporary", but it is not identified from a
few hundred days. The two components trade off along a ridge -- fitting it gave
an ATT r-hat of 1.7 with an effective sample size of 3, and the apparently
narrower intervals it produced were largely chains failing to explore.

The split is also something this study never reports. Only the counterfactual's
post-period average and its interval are reported, and splits that fit the data
equally well imply nearly the same forecast -- which is exactly why the data
cannot separate them.

So this fits the reduced form instead. Differencing removes the random walk, the
donor relationship survives differencing unchanged, and what is left is
stationary and can be described by a plain AR(k):

    dy_t ~ Normal(dD_t . beta + dSeason_t + sum_j phi_j u_{t-j},  sigma_u)
    where u_t = dy_t - dD_t . beta - dSeason_t

The forecast is rolled forward and cumulated back up from the last observed
level, so the counterfactual still has a permanent component -- integrating an
AR gives ARIMA(k,1,0), which is non-stationary in levels with a forecast fan
that grows without bound. What is given up is the *decomposition*, not the level.

The AR coefficients describe correlations between observable quantities rather
than an unobservable split, and there are no latent states, so the geometry is
benign: ATT ESS ~900 of 1000 draws with zero divergences, and 3-5x faster than
the state-space arms.
"""
from __future__ import annotations

import numpy as np

from scpanel.estimators.nnls import SCFit, _ar1, _block_se, att_diagnostics

WEEK = 7


def _weekly_design(n: int, offset: int = 0, dow: np.ndarray | None = None) -> np.ndarray:
    """WEEK-1 weekday dummies. Row position is only safe on a gap-free index."""
    phase = (
        np.asarray(dow, int)
        if dow is not None
        else (np.arange(offset, offset + n) % WEEK).astype(int)
    )
    return np.column_stack([(phase == k).astype(float) for k in range(1, WEEK)])


class BayesReducedFormSC:
    """Donor weights on a simplex, ARIMA(k,1,0) errors, predictive interval.

    `dirichlet_concentration` above 1 shrinks the weights toward equal
    weighting; 1.0 is uniform on the simplex, which is what the other arms use.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        draws: int = 1000,
        tune: int = 1000,
        chains: int = 2,
        random_seed: int = 0,
        ar_order: int = 5,
        use_donors: bool = True,
        dirichlet_concentration: float = 1.0,
        target_accept: float = 0.9,
        progressbar: bool = False,
    ):
        if ar_order < 1:
            raise ValueError("ar_order must be at least 1")
        self.alpha = alpha
        self.ar_order = ar_order
        self.use_donors = use_donors
        self.dirichlet_concentration = dirichlet_concentration
        self.random_seed = random_seed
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
        import pytensor.tensor as pt  # noqa: PLC0415

        y_pre = np.asarray(y_pre, float)
        y_post = np.asarray(y_post, float)
        d_pre = np.asarray(d_pre, float)
        d_post = np.asarray(d_post, float)
        n_pre, n_post = y_pre.size, y_post.size
        n_donors = d_pre.shape[1]
        k = min(self.ar_order, n_pre - 3)

        s_pre = _weekly_design(n_pre, 0, dow_pre)
        s_post = _weekly_design(n_post, n_pre, dow_post)

        # Difference across the whole window so the pre->post transition is a
        # genuine one-step change rather than a seam.
        dy = np.diff(np.concatenate([y_pre, y_post]))
        dD = np.diff(np.vstack([d_pre, d_post]), axis=0)
        dS = np.diff(np.vstack([s_pre, s_post]), axis=0)
        n_in = n_pre - 1
        dy_in, dD_in, dS_in = dy[:n_in], dD[:n_in], dS[:n_in]
        dD_f, dS_f = dD[n_in:], dS[n_in:]
        scale = float(np.std(dy_in, ddof=1)) or 1.0

        with pm.Model():
            if self.use_donors:
                beta = pm.Dirichlet(
                    "beta", a=np.full(n_donors, self.dirichlet_concentration)
                )
                donor_in = pm.math.dot(dD_in, beta)
            else:
                donor_in = 0.0
            season = pm.Normal("season", 0.0, scale * 5.0, shape=WEEK - 1)
            sigma_u = pm.HalfNormal("sigma_u", scale)
            # Partial-autocorrelation parameterisation: any pac in (-1,1)^k maps
            # to a stationary AR(k), so the sampler never enters the explosive
            # region (a common source of divergences).
            pac = pm.Uniform("pac", -1.0, 1.0, shape=k)
            phi = pt.zeros(k)
            for i in range(k):
                new = pt.set_subtensor(phi[i], pac[i])
                for j in range(i):
                    new = pt.set_subtensor(new[j], phi[j] - pac[i] * phi[i - 1 - j])
                phi = new
            phi = pm.Deterministic("phi", phi)

            mu = donor_in + pm.math.dot(dS_in, season)
            resid = dy_in - mu
            # Exact density of dy conditional on its first k values. Writing it
            # out avoids latent AR states entirely (and PyMC forbids
            # parameter-dependent `observed`).
            mean_t = mu[k:]
            for j in range(1, k + 1):
                mean_t = mean_t + phi[j - 1] * resid[k - j : n_in - j]
            pm.Normal("obs", mu=mean_t, sigma=sigma_u, observed=dy_in[k:])
            idata = pm.sample(**self.sample_kwargs)

        post = idata.posterior
        take = lambda v: post[v].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
        seas = take("season")
        su, ph = take("sigma_u").ravel(), take("phi")
        n_draws = seas.shape[0]
        b = take("beta") if self.use_donors else np.zeros((n_draws, n_donors))

        # In-sample AR innovations, per draw.
        u_in = dy_in[None, :] - (b @ dD_in.T + seas @ dS_in.T)

        rng = np.random.default_rng(self.random_seed)
        hist = u_in[:, -k:][:, ::-1].copy()  # most recent lag first
        dpath = np.empty((n_draws, n_post))
        for h in range(n_post):
            u_next = np.einsum("dk,dk->d", ph, hist) + rng.normal(size=n_draws) * su
            dpath[:, h] = (b @ dD_f[h]) + (seas @ dS_f[h]) + u_next
            hist = np.column_stack([u_next, hist[:, :-1]])
        # Integrate back to levels, anchored on the last observed pre-period day.
        cf = y_pre[-1] + np.cumsum(dpath, axis=1)

        att_draws = float(np.mean(y_post)) - cf.mean(axis=1)
        rhat, ess = att_diagnostics(
            att_draws, int(post.sizes["chain"]), int(post.sizes["draw"])
        )
        att = float(att_draws.mean())
        se = float(att_draws.std(ddof=1))
        lo, hi = np.percentile(
            att_draws, [100 * self.alpha / 2, 100 * (1 - self.alpha / 2)]
        )

        # One-step-ahead prediction errors on the level scale, which is the
        # in-sample residual this model actually forms.
        u_mean = u_in.mean(axis=0)
        innov = u_mean.copy()
        for j in range(1, k + 1):
            innov[k:] -= ph.mean(axis=0)[j - 1] * u_mean[k - j : n_in - j]
        pre_gap = np.concatenate([[0.0], innov])
        post_gap = y_post - cf.mean(axis=0)
        se_block, _ = _block_se(pre_gap, n_post)
        w = b.mean(axis=0)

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
            n_active=int((w > 1e-6).sum()) if self.use_donors else 0,
            mcmc_divergences=float(idata.sample_stats["diverging"].sum()),
            mcmc_att_rhat=rhat, mcmc_att_ess=ess,
            cf_post_lo=np.percentile(cf, 100 * self.alpha / 2, axis=0),
            cf_post_hi=np.percentile(cf, 100 * (1 - self.alpha / 2), axis=0),
        )
