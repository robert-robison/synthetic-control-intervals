"""Alternative aggregations used to widen the fingerprint range."""
import numpy as np
import pandas as pd
import pytest

from scpanel.fingerprint import variance_ratio
from scpanel.panels import load_panel
from scpanel.panels.variants import VARIANTS
from scpanel.placebo import _gap_variance_ratio


def test_registry_names_are_source_qualified():
    for name in VARIANTS:
        assert ":" in name, f"{name} should be 'source:level'"


def test_load_panel_routes_qualified_names():
    with pytest.raises(KeyError, match="unknown variant"):
        load_panel("favorita:not_a_level")


def test_gap_variance_ratio_is_one_for_white_noise():
    rng = np.random.default_rng(0)
    vals = [_gap_variance_ratio(rng.normal(size=280), 28) for _ in range(200)]
    assert np.mean(vals) == pytest.approx(1.0, abs=0.1)


def test_gap_variance_ratio_grows_for_a_random_walk():
    """A persistent component survives averaging, so block means stay spread out.
    This is the property lag-1 autocorrelation understates."""
    rng = np.random.default_rng(0)
    walk = [_gap_variance_ratio(np.cumsum(rng.normal(size=280)), 28) for _ in range(50)]
    assert np.mean(walk) > 3.0


def test_gap_variance_ratio_needs_enough_blocks():
    assert np.isnan(_gap_variance_ratio(np.arange(50.0), 28))


def test_panel_variance_ratio_matches_a_hand_case():
    idx = pd.date_range("2020-01-01", periods=280, freq="D")
    rng = np.random.default_rng(1)
    wide = pd.DataFrame(np.exp(rng.normal(size=(280, 4))), index=idx)
    assert variance_ratio(wide, 28) == pytest.approx(1.0, abs=0.5)
