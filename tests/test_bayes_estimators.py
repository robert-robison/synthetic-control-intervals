"""Contract tests for the dependence-modelling arms. Need the [causalpy] extra
(for pymc); skipped otherwise."""
import numpy as np
import pytest

from scpanel.synthetic import make_panel

pytest.importorskip("pymc", reason="optional [causalpy] extra not installed")

from scpanel.estimators.bayes_ar import BayesARSC, _seasonal_design  # noqa: E402
from scpanel.estimators.bayes_ll import BayesLocalLevelSC, _weekly_design  # noqa: E402

FAST = dict(draws=150, tune=150, chains=1)


@pytest.fixture(scope="module")
def problem():
    p = make_panel(n_units=9, n_periods=110, rho=0.6, seed=1)
    Y = np.log(p.values)
    return Y[:, 0], Y[:, 1:], 90


def test_weekly_design_uses_the_real_weekday_when_given():
    """Row position de-phases after a calendar gap, which Favorita and M5 both
    have (Christmas is dropped). The real weekday must win."""
    dow = np.array([0, 1, 2, 3, 4, 5, 6, 0, 2, 3])  # a day is missing at index 8
    d = _weekly_design(10, 0, dow=dow)
    assert d.shape == (10, 6)
    # index 8 is a Tuesday (2) by calendar, but would be a Monday (1) by position
    assert d[8, 1] == 1.0 and d[8, 0] == 0.0
    positional = _weekly_design(10, 0)
    assert not np.array_equal(d, positional)


def test_seasonal_design_carries_intercept_and_trend():
    x = _seasonal_design(14, offset=0)
    assert x.shape == (14, 8)  # intercept + trend + 6 weekly dummies
    assert np.allclose(x[:, 0], 1.0)
    assert x[1, 1] > x[0, 1]


@pytest.mark.slow
@pytest.mark.parametrize("use_donors", [True, False])
def test_local_level_returns_a_complete_fit(problem, use_donors):
    y, d, n_pre = problem
    fit = BayesLocalLevelSC(use_donors=use_donors, random_seed=1, **FAST).fit(
        y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:]
    )
    assert np.isfinite([fit.att, fit.se, fit.ci_low, fit.ci_high]).all()
    assert fit.ci_low < fit.att < fit.ci_high
    assert fit.pre_gap.shape == (n_pre,)
    assert fit.post_gap.shape == (len(y) - n_pre,)
    # Per-day counterfactual band, used by scripts/plot_counterfactuals.py
    assert fit.cf_post_lo.shape == fit.cf_post_hi.shape == fit.post_gap.shape
    assert (fit.cf_post_lo < fit.cf_post_hi).all()


@pytest.mark.slow
def test_donor_free_arm_ignores_the_donor_pool(problem):
    """The donor-free arm must not depend on the donors at all -- otherwise the
    donors-vs-no-donors comparison is not measuring what it claims."""
    y, d, n_pre = problem
    est = BayesLocalLevelSC(use_donors=False, random_seed=1, **FAST)
    a = est.fit(y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:])
    scrambled = d[:, ::-1] * 2.0
    b = est.fit(y[:n_pre], scrambled[:n_pre], y[n_pre:], scrambled[n_pre:])
    assert a.att == pytest.approx(b.att, abs=1e-9)
    assert a.se == pytest.approx(b.se, abs=1e-9)


@pytest.mark.slow
def test_reports_convergence_of_the_att_not_the_variance_parameters(problem):
    """Variance parameters can mix badly while the ATT is fine, because the
    forecast integrates over them -- on EIA-930 sigma_level hits r-hat 1.39 with
    an ESS of 5 on a fit whose ATT is at 1.007 and 432. The diagnostic has to be
    on the reported quantity, so it must be populated and sane."""
    y, d, n_pre = problem
    fit = BayesLocalLevelSC(use_donors=True, random_seed=1, draws=300, tune=300,
                            chains=2).fit(y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:])
    assert np.isfinite(fit.mcmc_att_rhat)
    assert np.isfinite(fit.mcmc_att_ess)
    assert fit.mcmc_att_rhat < 1.2
    assert fit.mcmc_att_ess > 50


def test_att_diagnostics_needs_matching_shapes():
    from scpanel.estimators.nnls import att_diagnostics

    rhat, ess = att_diagnostics(np.zeros(10), n_chains=3, n_draws=4)
    assert np.isnan(rhat) and np.isnan(ess)


@pytest.mark.slow
def test_ar_arm_estimates_a_level_offset(problem):
    """The AR likelihood scores innovations, which are blind to a constant
    offset, so the intercept has to absorb it. Shift the treated series and the
    intercept should move with it while the ATT stays put."""
    y, d, n_pre = problem
    est = BayesARSC(use_donors=True, random_seed=1, **FAST)
    base = est.fit(y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:])
    shifted = y + 0.5
    moved = est.fit(shifted[:n_pre], d[:n_pre], shifted[n_pre:], d[n_pre:])
    assert moved.att == pytest.approx(base.att, abs=0.15)


@pytest.mark.slow
def test_reduced_form_returns_a_complete_fit(problem):
    from scpanel.estimators import BayesReducedFormSC

    y, d, n_pre = problem
    fit = BayesReducedFormSC(ar_order=3, random_seed=1, **FAST).fit(
        y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:]
    )
    assert np.isfinite([fit.att, fit.se, fit.ci_low, fit.ci_high]).all()
    assert fit.ci_low < fit.att < fit.ci_high
    assert fit.post_gap.shape == (len(y) - n_pre,)
    assert fit.cf_post_lo.shape == fit.post_gap.shape
    assert (fit.cf_post_lo < fit.cf_post_hi).all()
    # weights still live on the simplex
    assert fit.weights.min() >= -1e-9
    assert fit.weights.sum() == pytest.approx(1.0, abs=1e-6)


def test_reduced_form_rejects_a_bad_ar_order():
    from scpanel.estimators import BayesReducedFormSC

    with pytest.raises(ValueError, match="ar_order"):
        BayesReducedFormSC(ar_order=0)


@pytest.mark.slow
def test_reduced_form_forecast_fan_grows_with_horizon(problem):
    """Integrating an AR gives ARIMA(k,1,0), which is non-stationary in levels.
    The counterfactual band must therefore widen with the horizon -- that is the
    permanent component surviving the reparameterisation."""
    from scpanel.estimators import BayesReducedFormSC

    y, d, n_pre = problem
    fit = BayesReducedFormSC(ar_order=3, random_seed=1, **FAST).fit(
        y[:n_pre], d[:n_pre], y[n_pre:], d[n_pre:]
    )
    band = fit.cf_post_hi - fit.cf_post_lo
    assert band[-1] > band[0]
