import numpy as np
import pandas as pd
import pytest

from scpanel.synthetic import make_panel
from scpanel.placebo import PlaceboConfig, run_placebos, _effect_multiplier




def test_runs_and_is_reproducible():
    p = make_panel()
    cfg = PlaceboConfig(n_pre=100, n_post=14, n_donors=10, n_reps=25, rank_inference=False)
    a = run_placebos(p, cfg, seed=7)
    b = run_placebos(p, cfg, seed=7)
    assert len(a) == 25
    pd.testing.assert_frame_equal(a, b)


def test_split_runs_concatenate_to_the_full_run():
    """Chunks run in parallel must be the same replicates as one unsplit run."""
    p = make_panel()
    cfg = PlaceboConfig(n_pre=100, n_post=14, n_donors=10, n_reps=25, rank_inference=False)
    full = run_placebos(p, cfg, seed=7)
    parts = pd.concat(
        [run_placebos(p, cfg, seed=7, reps=range(lo, hi)) for lo, hi in [(0, 9), (9, 25)]],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(full, parts)


class _CountingEstimator:
    """Records the fit counter at each fit, as the MCMC estimators seed from it."""

    def __init__(self):
        from scpanel.estimators import SimplexSC

        self._inner, self._n_fits, self.seen = SimplexSC(), 0, []

    def fit(self, *a, **k):
        self.seen.append(self._n_fits)
        self._n_fits += 1
        return self._inner.fit(*a, **k)


def test_split_runs_set_the_fit_counter_an_unsplit_run_would_reach():
    p = make_panel()
    cfg = PlaceboConfig(n_pre=100, n_post=14, n_donors=10, n_reps=12, rank_inference=False)
    full = _CountingEstimator()
    run_placebos(p, cfg, seed=7, estimator=full)
    tail = _CountingEstimator()
    run_placebos(p, cfg, seed=7, estimator=tail, reps=range(5, 12))
    assert tail.seen == full.seen[5:]


def test_different_seeds_differ():
    p = make_panel()
    cfg = PlaceboConfig(n_pre=100, n_post=14, n_donors=10, n_reps=25, rank_inference=False)
    assert not run_placebos(p, cfg, seed=1)["att"].equals(
        run_placebos(p, cfg, seed=2)["att"]
    )


def test_null_arm_effects_are_centered_on_zero():
    p = make_panel(seed=11)
    cfg = PlaceboConfig(n_pre=120, n_post=14, n_donors=12, n_reps=600, rank_inference=False)
    res = run_placebos(p, cfg, seed=3)
    # Tolerance is 3x the Monte Carlo SE of the mean, not an arbitrary constant.
    mc_se = res["effect_pct"].std(ddof=1) / np.sqrt(len(res))
    assert abs(res["effect_pct"].mean()) < 3 * mc_se
    assert abs(res["att"].mean()) < 0.005


def test_multiple_treated_units_stay_centred_under_the_null():
    """Treated units are averaged: a sum would sit ~log(3) above every donor,
    outside the simplex's reach, and show up as a spurious effect."""
    p = make_panel(seed=21)
    cfg = PlaceboConfig(n_pre=120, n_post=14, n_donors=12, n_treated=3, n_reps=200,
                        rank_inference=False)
    res = run_placebos(p, cfg, seed=5)
    mc_se = res["att"].std(ddof=1) / np.sqrt(len(res))
    assert abs(res["att"].mean()) < 4 * mc_se
    assert abs(res["att"].mean()) < 0.02


def test_injected_effect_is_recovered_on_average():
    p = make_panel(seed=12)
    cfg = PlaceboConfig(
        n_pre=120, n_post=14, n_donors=12, n_reps=120, tau=0.10, rank_inference=False
    )
    res = run_placebos(p, cfg, seed=3)
    assert res["effect_pct"].mean() == pytest.approx(10.0, abs=1.5)


def test_ramp_delivers_about_half_the_step_effect():
    p = make_panel(seed=13)
    kw = dict(n_pre=120, n_post=20, n_donors=12, n_reps=150, tau=0.20, rank_inference=False)
    step = run_placebos(p, PlaceboConfig(effect_shape="step", **kw), seed=4)
    ramp = run_placebos(p, PlaceboConfig(effect_shape="ramp", **kw), seed=4)
    assert ramp["effect_pct"].mean() == pytest.approx(step["effect_pct"].mean() / 2, rel=0.25)


def test_effect_multiplier_shapes():
    rng = np.random.default_rng(0)
    cfg = PlaceboConfig(tau=0.1, effect_shape="step")
    assert np.allclose(_effect_multiplier(cfg, 5, 2, rng), 1.1)
    ramp = _effect_multiplier(PlaceboConfig(tau=0.1, effect_shape="ramp"), 4, 1, rng)
    assert ramp[-1, 0] == pytest.approx(1.1)
    assert ramp[0, 0] == pytest.approx(1.025)


def test_window_longer_than_panel_raises():
    p = make_panel(n_periods=50)
    with pytest.raises(ValueError, match="exceeds panel length"):
        run_placebos(p, PlaceboConfig(n_pre=100, n_post=14, n_reps=1), seed=0)


def test_calibrated_when_units_are_independent_and_iid():
    """Anchor for the whole study: with no common factor and no serial
    correlation, the pre-period-SE test is close to nominal. Miscalibration
    found on real panels is therefore a property of the panels, not a bug."""
    p = make_panel(n_units=40, n_periods=500, rho=0.0, seed=11)
    cfg = PlaceboConfig(n_pre=180, n_post=14, n_donors=15, n_reps=600, rank_inference=False)
    fpr = run_placebos(p, cfg, seed=3)["reject"].mean()
    assert 0.02 < fpr < 0.10


def test_cross_correlation_alone_does_not_break_calibration():
    """A pure common factor tightens the pre-period fit a lot but leaves the
    false positive rate alone, because the post-period gap shrinks by the same
    factor as the estimated SE."""
    kw = dict(n_units=40, n_periods=500, seed=11)
    cfg = PlaceboConfig(n_pre=180, n_post=14, n_donors=15, n_reps=600, rank_inference=False)
    lo = run_placebos(make_panel(rho=0.0, **kw), cfg, seed=3)
    hi = run_placebos(make_panel(rho=0.9, **kw), cfg, seed=3)
    assert hi["fit_ratio"].mean() < 0.5 * lo["fit_ratio"].mean()
    assert abs(hi["reject"].mean() - lo["reject"].mean()) < 0.04


def test_group_rank_test_is_calibrated_on_exchangeable_units():
    """Under exchangeability the group-matched permutation p-value is uniform,
    so it should reject near alpha, and its p-values are bounded below by
    1 / (n_groups + 1)."""
    from scpanel.placebo import group_rank_test

    rng = np.random.default_rng(0)
    rejections, pvals = 0, []
    for rep in range(150):
        t, n, f = 60, 25, rng.normal(0, 1, (60, 1))
        units = f + rng.normal(0, 0.5, (t, n)).cumsum(axis=0) * 0.1 + rng.normal(0, 0.3, (t, n))
        treated = rng.choice(n, size=3, replace=False)
        out = group_rank_test(units, treated, 45, 0.05, np.random.default_rng(rep), n_groups=99)
        rejections += out["reject_rank_group"]
        pvals.append(out["pvalue_rank_group"])
    assert min(pvals) >= 1 / 100
    assert rejections / 150 < 0.12
