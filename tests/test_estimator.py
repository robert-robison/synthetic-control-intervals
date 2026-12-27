import numpy as np
import pytest

from scpanel.estimators.nnls import SimplexSC, solve_simplex, _ar1


def test_simplex_weights_are_a_simplex():
    rng = np.random.default_rng(0)
    d = rng.normal(10, 1, size=(100, 8))
    y = d @ np.array([0.5, 0.5, 0, 0, 0, 0, 0, 0])
    w = solve_simplex(y, d)
    assert w.min() >= -1e-9
    assert w.sum() == pytest.approx(1.0, abs=1e-6)


def test_recovers_known_convex_combination():
    rng = np.random.default_rng(1)
    d = rng.normal(10, 2, size=(200, 5))
    truth = np.array([0.6, 0.4, 0.0, 0.0, 0.0])
    w = solve_simplex(d @ truth, d)
    assert np.allclose(w, truth, atol=1e-3)


def test_recovers_injected_effect_on_clean_data():
    rng = np.random.default_rng(2)
    d = rng.normal(10, 2, size=(160, 6))
    truth = np.array([0.5, 0.5, 0, 0, 0, 0])
    y = d @ truth
    y_post = y[120:] + 3.0
    fit = SimplexSC().fit(y[:120], d[:120], y_post, d[120:])
    assert fit.att == pytest.approx(3.0, abs=1e-6)


def test_perfect_fit_gives_no_usable_se():
    """A degenerate but instructive case: zero in-sample residual implies an
    infinitely confident interval. This is the failure mode in miniature."""
    rng = np.random.default_rng(3)
    d = rng.normal(10, 2, size=(60, 4))
    y = d @ np.array([0.5, 0.5, 0.0, 0.0])
    fit = SimplexSC().fit(y[:40], d[:40], y[40:], d[40:])
    assert fit.pre_rmse < 1e-8
    assert not fit.reject  # att is also ~0 here, so no rejection


def test_ar1_of_white_noise_is_near_zero():
    x = np.random.default_rng(4).normal(size=5000)
    assert abs(_ar1(x)) < 0.05


def test_ar1_detects_persistence():
    rng = np.random.default_rng(5)
    x = np.zeros(5000)
    for t in range(1, 5000):
        x[t] = 0.7 * x[t - 1] + rng.normal()
    assert _ar1(x) == pytest.approx(0.7, abs=0.05)


def test_hac_se_matches_the_naive_se_on_white_noise():
    """With no autocorrelation the Newey-West inflation factor is 1, so the HAC
    SE must collapse to sd(gap)/sqrt(n_post)."""
    from scpanel.estimators.nnls import _hac_se

    rng = np.random.default_rng(0)
    ratios = []
    for _ in range(200):
        g = rng.normal(size=180)
        ratios.append(_hac_se(g, 28) / (g.std(ddof=1) / np.sqrt(28)))
    assert np.mean(ratios) == pytest.approx(1.0, abs=0.1)


def test_hac_se_exceeds_the_naive_se_when_the_gap_is_persistent():
    from scpanel.estimators.nnls import _hac_se

    rng = np.random.default_rng(0)
    ratios = []
    for _ in range(100):
        e = np.zeros(180)
        w = rng.normal(size=180)
        for t in range(1, 180):
            e[t] = 0.7 * e[t - 1] + w[t]
        ratios.append(_hac_se(e, 28) / (e.std(ddof=1) / np.sqrt(28)))
    assert np.mean(ratios) > 1.5


def test_backtest_se_needs_a_long_enough_pre_period():
    from scpanel.estimators.nnls import _backtest_se

    rng = np.random.default_rng(0)
    assert np.isnan(_backtest_se(rng.normal(size=90), rng.normal(size=(90, 5)), 28))


def test_backtest_se_is_positive_and_finite():
    from scpanel.estimators.nnls import _backtest_se

    rng = np.random.default_rng(0)
    d = np.exp(rng.normal(size=(180, 8)))
    y = d @ np.full(8, 1 / 8) + rng.normal(scale=0.05, size=180)
    se = _backtest_se(y, d, 28)
    assert np.isfinite(se) and se > 0
