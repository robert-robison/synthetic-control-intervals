"""CausalPy adapter: same interface as SimplexSC, Bayesian uncertainty instead.

CausalPy's WeightedSumFitter is close to our simplex-NNLS point estimator (a
Dirichlet prior over donor weights), so this arm isolates the *inference*
procedure rather than the estimator. Its likelihood is still fit on the
pre-period alone, which is why we expect it to inherit the same miscalibration.

Two interval flavours are reported, because the distinction is exactly what the
study is about:

  mu   -- posterior of the counterfactual conditional mean. Narrower; this is
          what CausalPy plots and what `post_impact` gives.
  ppc  -- posterior predictive, adding observation noise y_hat_sigma. Wider,
          and the honest interval for a *realized* post-period average.

Both come out of a single MCMC fit -- ppc is the mu draws plus observation
noise, so sampling twice would only buy sampler variance. That makes the two a
paired comparison on identical draws, and halves the cost of the arm.

Import is deliberately lazy: causalpy pulls the whole pymc/pytensor stack and is
an optional extra (`uv pip install -e ".[causalpy]"`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scpanel.estimators.nnls import SCFit, _ar1, _block_se


class CausalPySC:
    """Drop-in alternative to SimplexSC backed by causalpy.SyntheticControl.

    Parameters mirror the pymc sampler knobs. Both interval flavours are always
    reported; `interval` selects which one drives the primary `se`/`ci`/`reject`
    fields, with ppc always additionally available as the `*_ppc` fields.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        draws: int = 1000,
        tune: int = 1000,
        chains: int = 2,
        interval: str = "mu",
        random_seed: int = 0,
        progressbar: bool = False,
    ):
        if interval not in ("mu", "ppc"):
            raise ValueError(f"interval must be 'mu' or 'ppc', got {interval!r}")
        self.alpha = alpha
        self.interval = interval
        # Per-fit counter: a seed fixed at construction would give every
        # replicate the same ppc noise matrix, so its realised spread would bias
        # every interval the same way. Deterministic, but not shared.
        self._n_fits = 0
        self.sample_kwargs = dict(
            draws=draws,
            tune=tune,
            chains=chains,
            random_seed=random_seed,
            progressbar=progressbar,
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
        import causalpy as cp  # noqa: PLC0415 -- optional heavy dependency

        n_pre, n_donors = np.shape(d_pre)
        n_post = np.shape(d_post)[0]

        donor_cols = [f"d{i}" for i in range(n_donors)]
        df = pd.DataFrame(
            np.vstack([np.column_stack([y_pre, d_pre]), np.column_stack([y_post, d_post])]),
            columns=["treated", *donor_cols],
        )

        result = cp.SyntheticControl(
            df,
            n_pre,  # treatment_time as a positional index into the reset index
            control_units=donor_cols,
            treated_units=["treated"],
            model=cp.pymc_models.WeightedSumFitter(sample_kwargs=self.sample_kwargs),
        )

        post = self._impact(result, "post")  # (n_draws, n_post), conditional mean
        pre = self._impact(result, "pre")  # (n_draws, n_pre)

        # ppc = the same draws plus observation noise. Noise is added per
        # observation and then averaged, so it enters the ATT at sigma/sqrt(n_post)
        # -- the right width for a *realized* post-period average.
        sigma = self._sigma(result)  # (n_draws, 1)
        rng = np.random.default_rng(self.sample_kwargs["random_seed"] + self._n_fits)
        self._n_fits += 1
        post_ppc = post + rng.normal(0.0, 1.0, size=post.shape) * sigma

        mu_stats = self._interval_stats(post.mean(axis=1))
        ppc_stats = self._interval_stats(post_ppc.mean(axis=1))
        primary = mu_stats if self.interval == "mu" else ppc_stats

        att = primary["att"]
        se = primary["se"]
        lo, hi = primary["ci_low"], primary["ci_high"]

        pre_gap = pre.mean(axis=0)
        post_gap = post.mean(axis=0)
        weights = (
            result.idata.posterior["beta"].mean(dim=("chain", "draw")).values.ravel()
        )
        se_block, _ = _block_se(pre_gap, n_post)

        return SCFit(
            weights=weights,
            att=att,
            se=se,
            se_block=float(se_block),
            # The block SE is reported for comparability with SimplexSC but is
            # not this estimator's own decision rule, so it does not drive a
            # separate rejection here.
            reject_block=False,
            tstat=att / se if se > 0 else np.nan,
            pvalue=primary["pvalue"],
            reject=primary["reject"],
            ci_low=float(lo),
            ci_high=float(hi),
            pre_gap=pre_gap,
            post_gap=post_gap,
            pre_rmse=float(np.sqrt(np.mean(pre_gap**2))),
            post_rmse=float(np.sqrt(np.mean(post_gap**2))),
            gap_ar1=_ar1(pre_gap),
            post_gap_ar1=_ar1(post_gap),
            n_active=int((weights > 1e-6).sum()),
            se_ppc=ppc_stats["se"],
            ci_low_ppc=ppc_stats["ci_low"],
            ci_high_ppc=ppc_stats["ci_high"],
            pvalue_ppc=ppc_stats["pvalue"],
            reject_ppc=ppc_stats["reject"],
            **self._diagnostics(result),
        )

    def _diagnostics(self, result) -> dict:
        """Sampler health on the ATT, the quantity the study reports."""
        import arviz as az  # noqa: PLC0415 -- ships with causalpy
        import xarray as xr  # noqa: PLC0415

        att = result.post_impact.mean(dim="obs_ind")
        # Squeeze only the trailing unit dim -- squeezing blindly would drop
        # `chain` itself when chains=1, which arviz then rejects.
        extra = [d for d in att.dims if d not in ("chain", "draw")]
        if extra:
            att = att.squeeze(dim=extra, drop=True)
        ds = xr.Dataset({"att": att})
        try:
            rhat = float(az.rhat(ds).att)
        except Exception:  # single chain: r-hat is undefined
            rhat = np.nan
        return {
            "mcmc_divergences": float(result.idata.sample_stats["diverging"].sum()),
            "mcmc_att_rhat": rhat,
            "mcmc_att_ess": float(az.ess(ds).att),
        }

    def _interval_stats(self, att_draws: np.ndarray) -> dict:
        """Point estimate, SE and interval from one set of ATT draws."""
        lo, hi = np.percentile(
            att_draws, [100 * self.alpha / 2, 100 * (1 - self.alpha / 2)]
        )
        return {
            "att": float(att_draws.mean()),
            "se": float(att_draws.std(ddof=1)),
            "ci_low": float(lo),
            "ci_high": float(hi),
            # Bayesian: the "p-value" is the two-sided posterior tail mass at 0.
            "pvalue": float(
                2 * min((att_draws <= 0).mean(), (att_draws >= 0).mean())
            ),
            "reject": bool(lo > 0 or hi < 0),
        }

    def _sigma(self, result) -> np.ndarray:
        """Observation-noise SD draws, shaped (n_draws, 1) to broadcast."""
        sigma = (
            result.idata.posterior["y_hat_sigma"]
            .stack(sample=("chain", "draw"))
            .transpose("sample", ...)
        )
        return np.asarray(sigma).reshape(-1, 1)

    def _impact(self, result, period: str) -> np.ndarray:
        """Conditional-mean impact draws as (n_draws, n_obs)."""
        impact = getattr(result, f"{period}_impact")
        arr = impact.stack(sample=("chain", "draw")).transpose("sample", "obs_ind", ...)
        return np.asarray(arr).reshape(arr.shape[0], arr.shape[1])
