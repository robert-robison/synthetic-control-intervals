"""Adapter contract tests. Skipped unless the [causalpy] extra is installed."""
import numpy as np
import pytest

from scpanel.synthetic import make_panel
from scpanel.estimators import SimplexSC

pytest.importorskip("causalpy", reason="optional [causalpy] extra not installed")

from scpanel.estimators import CausalPySC  # noqa: E402

# MCMC is slow here; keep draws small and problems tiny.
FAST = dict(draws=200, tune=200, chains=1)


@pytest.fixture(scope="module")
def problem():
    p = make_panel(n_units=11, n_periods=100, rho=0.6, seed=1)
    Y = np.log(p.values)
    return Y[:, 0], Y[:, 1:], 80


def test_rejects_bad_interval_argument():
    with pytest.raises(ValueError, match="interval must be"):
        CausalPySC(interval="nope")


@pytest.mark.slow
def test_agrees_with_nnls_on_the_point_estimate(problem):
    """Same estimator, different inference: ATT should match closely even though
    the intervals do not."""
    y, d, n_pre = problem
    nn = SimplexSC().fit(y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:])
    cp = CausalPySC(**FAST).fit(y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:])
    assert cp.att == pytest.approx(nn.att, abs=0.02)
    assert np.corrcoef(cp.weights, nn.weights)[0, 1] > 0.8


@pytest.mark.slow
def test_recovers_injected_effect(problem):
    y, d, n_pre = problem
    y = y.copy()
    y[n_pre:] += np.log1p(0.10)
    fit = CausalPySC(**FAST).fit(y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:])
    assert fit.att == pytest.approx(np.log1p(0.10), abs=0.06)


@pytest.mark.slow
def test_ppc_interval_is_wider_than_mu_interval(problem):
    """The whole point of the two flavours: adding observation noise must widen
    the interval. CausalPy's default (mu) is the narrow one. Both come from one
    fit, so this is a paired comparison on identical draws."""
    y, d, n_pre = problem
    fit = CausalPySC(interval="mu", **FAST).fit(y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:])
    assert fit.se_ppc > 2 * fit.se
    assert (fit.ci_high_ppc - fit.ci_low_ppc) > (fit.ci_high - fit.ci_low)


@pytest.mark.slow
def test_interval_argument_selects_the_primary_fields(problem):
    """`interval` only chooses which flavour drives se/ci/reject; the ppc fields
    are populated either way, and must agree between the two settings."""
    y, d, n_pre = problem
    mu = CausalPySC(interval="mu", **FAST).fit(y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:])
    ppc = CausalPySC(interval="ppc", **FAST).fit(y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:])
    assert ppc.se == pytest.approx(ppc.se_ppc)
    assert ppc.ci_low == pytest.approx(ppc.ci_low_ppc)
    assert ppc.reject == ppc.reject_ppc
    # Same seed, same posterior: the ppc fields match across both settings.
    assert mu.se_ppc == pytest.approx(ppc.se_ppc, rel=0.05)
    assert mu.se < mu.se_ppc


@pytest.mark.slow
def test_mu_interval_matches_causalpy_own_reporting(problem):
    """The interval extraction is hand-rolled, so pin it against CausalPy's own
    reporting path -- if the library's model or our extraction drifts, this
    fails rather than silently changing the headline.

    The point estimate must agree. The interval bounds agree only up to
    convention: we take equal-tailed percentiles, so the rejection rule matches
    the symmetric t-interval the NNLS arm uses, whereas `effect_summary`
    reports a highest-density interval. The two coincide for a symmetric
    posterior and drift apart as it skews.
    """
    import causalpy as cp
    import pandas as pd

    y, d, n_pre = problem
    fit = CausalPySC(random_seed=1, **FAST).fit(
        y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:]
    )

    cols = [f"d{i}" for i in range(d.shape[1])]
    df = pd.DataFrame(np.column_stack([y, d]), columns=["treated", *cols])
    result = cp.SyntheticControl(
        df, n_pre, control_units=cols, treated_units=["treated"],
        model=cp.pymc_models.WeightedSumFitter(
            sample_kwargs=dict(random_seed=1, progressbar=False, **FAST)
        ),
    )
    theirs = result.effect_summary(alpha=0.05, direction="two-sided").table.loc["average"]

    assert fit.att == pytest.approx(float(theirs["mean"]), abs=1e-3)
    assert fit.ci_low == pytest.approx(float(theirs["hdi_lower"]), abs=0.01)
    assert fit.ci_high == pytest.approx(float(theirs["hdi_upper"]), abs=0.01)


@pytest.mark.slow
def test_returns_a_complete_scfit(problem):
    y, d, n_pre = problem
    fit = CausalPySC(**FAST).fit(y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:])
    assert fit.pre_gap.shape == (n_pre,)
    assert fit.post_gap.shape == (len(y) - n_pre,)
    assert fit.weights.shape == (d.shape[1],)
    assert np.isfinite([fit.att, fit.se, fit.ci_low, fit.ci_high]).all()
    assert fit.ci_low < fit.att < fit.ci_high
    assert 0.0 <= fit.pvalue <= 1.0
    assert np.isfinite([fit.se_ppc, fit.ci_low_ppc, fit.ci_high_ppc]).all()
    assert 0.0 <= fit.pvalue_ppc <= 1.0
