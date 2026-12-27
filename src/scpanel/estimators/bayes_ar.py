"""Bayesian synthetic control with AR(1) errors, and a donor-free counterpart.

Two separate failures were isolated on the CausalPy arm:

  1. its default interval is the posterior of the conditional mean -- a
     confidence interval, where the decision needs a prediction interval;
  2. even its posterior predictive assumes iid observations, so serial
     correlation in the gap breaks it (2% -> 34% FPR going iid -> AR(0.6)).

This estimator addresses both. Errors are AR(1), and the interval is the
predictive distribution of the counterfactual post-period *average*, simulated
forward from the last pre-period residual rather than read off the in-sample
fit.

`use_donors=False` swaps the donor design matrix for a deterministic trend plus
weekly basis, holding the likelihood, the priors on the error process and the
inference procedure identical. That is the controlled test of whether donors
carry information a pure time-series counterfactual does not.
"""
from __future__ import annotations

import numpy as np

from scpanel.estimators.nnls import SCFit, _ar1, _block_se, att_diagnostics

RHO_BOUND = 0.99  # keep the AR(1) stationary and the t=0 variance finite


def _seasonal_design(
    n: int, offset: int = 0, period: int = 7, dow: np.ndarray | None = None
) -> np.ndarray:
    """Intercept, linear trend and a weekly dummy basis.

    `dow` must be the real calendar weekday. Row position is a valid stand-in
    only on a gap-free index, which Favorita and M5 are not -- both drop
    Christmas Day, shifting the phase for the remainder of the window.
    """
    t = np.arange(offset, offset + n, dtype=float)
    cols = [np.ones(n), t / 100.0]
    phase = np.asarray(dow, int) if dow is not None else (t.astype(int) % period)
    for k in range(1, period):  # period-1 dummies; k=0 folds into the intercept
        cols.append((phase == k).astype(float))
    return np.column_stack(cols)


class BayesARSC:
    """Synthetic control (or a donor-free time-series model) with AR(1) errors.

    Parameters mirror the pymc sampler knobs. `use_donors=False` builds the
    counterfactual from trend and seasonality alone, ignoring the donor pool.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        draws: int = 1000,
        tune: int = 1000,
        chains: int = 2,
        random_seed: int = 0,
        use_donors: bool = True,
        progressbar: bool = False,
    ):
        self.alpha = alpha
        self.use_donors = use_donors
        self.random_seed = random_seed
        self.sample_kwargs = dict(
            draws=draws, tune=tune, chains=chains,
            random_seed=random_seed, progressbar=progressbar,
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
        import pymc as pm  # noqa: PLC0415 -- optional heavy dependency

        y_pre = np.asarray(y_pre, float)
        y_post = np.asarray(y_post, float)
        n_pre, n_post = y_pre.size, y_post.size

        if self.use_donors:
            x_pre = np.asarray(d_pre, float)
            x_post = np.asarray(d_post, float)
        else:
            x_pre = _seasonal_design(n_pre, offset=0, dow=dow_pre)
            x_post = _seasonal_design(n_post, offset=n_pre, dow=dow_post)

        with pm.Model():
            if self.use_donors:
                # Same simplex geometry as the NNLS and CausalPy arms.
                beta = pm.Dirichlet("beta", a=np.ones(x_pre.shape[1]))
            else:
                # Unconstrained: the design is a basis, not a set of donors.
                beta = pm.Normal(
                    "beta", mu=0.0, sigma=10.0, shape=x_pre.shape[1],
                    initval=np.linalg.lstsq(x_pre, y_pre, rcond=None)[0],
                )
            sigma = pm.HalfNormal("sigma", sigma=1.0)
            rho = pm.Uniform("rho", -RHO_BOUND, RHO_BOUND)
            # The AR likelihood scores innovations, (y_t - rho*y_{t-1}) minus the
            # same transform of the mean. That is partial differencing, and
            # differencing carries no information about the level -- so a constant
            # offset between the donor combination and the treated unit costs
            # almost nothing, and the counterfactual then decays to a biased
            # level. A free intercept estimates that offset instead of forcing it
            # through the simplex. It is the role a unit fixed effect plays in
            # synthetic difference-in-differences.
            intercept = pm.Normal("intercept", mu=0.0, sigma=10.0)

            mu = pm.math.dot(x_pre, beta) + intercept
            # Exact stationary AR(1) likelihood: the first observation carries the
            # marginal variance, the rest are conditional on their predecessor.
            pm.Normal(
                "y0", mu=mu[0], sigma=sigma / pm.math.sqrt(1.0 - rho**2),
                observed=y_pre[0],
            )
            pm.Normal(
                "y", mu=mu[1:] + rho * (y_pre[:-1] - mu[:-1]), sigma=sigma,
                observed=y_pre[1:],
            )
            idata = pm.sample(**self.sample_kwargs)

        post = idata.posterior
        b = post["beta"].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
        rho_d = post["rho"].stack(s=("chain", "draw")).to_numpy().ravel()
        sig_d = post["sigma"].stack(s=("chain", "draw")).to_numpy().ravel()

        icept = post["intercept"].stack(s=("chain", "draw")).to_numpy().ravel()[:, None]
        mu_pre = b @ x_pre.T + icept  # (draws, n_pre)
        mu_post = b @ x_post.T + icept  # (draws, n_post)

        # Predictive distribution of the counterfactual post-period average.
        # The last pre-period residual persists into the post window at rate rho,
        # so it belongs in the counterfactual rather than in the gap.
        rng = np.random.default_rng(self.random_seed)
        u = y_pre[-1] - mu_pre[:, -1]
        u_path = np.empty((b.shape[0], n_post))
        for h in range(n_post):
            u = rho_d * u + rng.normal(0.0, 1.0, size=u.shape) * sig_d
            u_path[:, h] = u
        cf_daily = mu_post + u_path
        cf_mean = cf_daily.mean(axis=1)

        att_draws = float(np.mean(y_post)) - cf_mean
        rhat, ess = att_diagnostics(
            att_draws, int(post.sizes["chain"]), int(post.sizes["draw"])
        )
        att = float(att_draws.mean())
        se = float(att_draws.std(ddof=1))
        lo, hi = np.percentile(
            att_draws, [100 * self.alpha / 2, 100 * (1 - self.alpha / 2)]
        )

        w = b.mean(axis=0)
        pre_gap = y_pre - mu_pre.mean(axis=0)
        post_gap = y_post - mu_post.mean(axis=0)
        se_block, _ = _block_se(pre_gap, n_post)

        return SCFit(
            weights=w,
            att=att,
            se=se,
            se_block=float(se_block),
            reject_block=False,
            tstat=att / se if se > 0 else np.nan,
            pvalue=float(2 * min((att_draws <= 0).mean(), (att_draws >= 0).mean())),
            reject=bool(lo > 0 or hi < 0),
            ci_low=float(lo),
            ci_high=float(hi),
            pre_gap=pre_gap,
            post_gap=post_gap,
            pre_rmse=float(np.sqrt(np.mean(pre_gap**2))),
            post_rmse=float(np.sqrt(np.mean(post_gap**2))),
            gap_ar1=_ar1(pre_gap),
            post_gap_ar1=_ar1(post_gap),
            n_active=int((w > 1e-6).sum()) if self.use_donors else w.size,
            mcmc_att_rhat=rhat,
            mcmc_att_ess=ess,
            mcmc_divergences=float(idata.sample_stats["diverging"].sum()),
            cf_post_lo=np.percentile(cf_daily, 100 * self.alpha / 2, axis=0),
            cf_post_hi=np.percentile(cf_daily, 100 * (1 - self.alpha / 2), axis=0),
        )
