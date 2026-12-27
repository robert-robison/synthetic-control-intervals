import numpy as np
import pandas as pd
import pytest

from scpanel.fingerprint import (
    deseasonalized_logs,
    mean_pairwise_corr,
    pc1_share,
    panel_fingerprint,
)
from scpanel.synthetic import make_panel


def test_day_of_week_effect_is_removed():
    idx = pd.date_range("2015-01-01", periods=364, freq="D")
    rng = np.random.default_rng(0)
    base = rng.normal(5, 0.1, size=(364, 3))
    dow_bump = np.where(np.asarray(idx.dayofweek)[:, None] >= 5, 1.0, 0.0)
    wide = pd.DataFrame(np.exp(base + dow_bump), index=idx, columns=list("abc"))
    resid = deseasonalized_logs(wide)
    by_dow = resid.groupby(resid.index.dayofweek).mean().to_numpy()
    assert np.abs(by_dow).max() < 1e-10


def test_correlated_panel_scores_higher_on_both_metrics():
    lo = make_panel(rho=0.0, seed=1)
    hi = make_panel(rho=0.8, seed=1)
    f_lo, f_hi = panel_fingerprint(lo), panel_fingerprint(hi)
    assert f_hi["mean_pairwise_corr"] > f_lo["mean_pairwise_corr"] + 0.3
    assert f_hi["pc1_share"] > f_lo["pc1_share"] + 0.2


def test_pc1_share_bounds():
    f = panel_fingerprint(make_panel(rho=0.5, seed=2))
    assert 0.0 < f["pc1_share"] <= 1.0
    assert f["n_units"] == 20


def test_mean_pairwise_corr_of_identical_series_is_one():
    idx = pd.date_range("2015-01-01", periods=200, freq="D")
    s = np.random.default_rng(0).normal(5, 0.2, size=200)
    df = pd.DataFrame({"a": s, "b": s, "c": s}, index=idx)
    assert mean_pairwise_corr(df) == pytest.approx(1.0)
    assert pc1_share(df) == pytest.approx(1.0, abs=1e-6)
