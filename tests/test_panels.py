import numpy as np
import pandas as pd
import pytest

from scpanel.panel import Panel
from scpanel.panels import LOADERS, load_panel


def test_registry_has_headline_and_held_out_panels():
    # Three development panels, plus the two held out under PREREGISTRATION.md.
    assert set(LOADERS) == {"favorita", "m5", "eia930", "cta", "rossmann"}


def test_unknown_panel_raises():
    with pytest.raises(KeyError, match="unknown panel"):
        load_panel("nope")


def test_panel_requires_datetime_index():
    df = pd.DataFrame(np.ones((5, 2)), columns=["a", "b"])
    with pytest.raises(TypeError, match="DatetimeIndex"):
        Panel("x", "y", df, pd.DataFrame(index=["a", "b"]))


def test_panel_requires_sorted_index():
    idx = pd.to_datetime(["2020-01-02", "2020-01-01"])
    df = pd.DataFrame(np.ones((2, 2)), index=idx, columns=["a", "b"])
    with pytest.raises(ValueError, match="sorted"):
        Panel("x", "y", df, pd.DataFrame(index=["a", "b"]))


def test_describe_reports_shape():
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    df = pd.DataFrame(np.ones((10, 3)), index=idx, columns=list("abc"))
    d = Panel("x", "y", df, pd.DataFrame(index=list("abc"))).describe()
    assert d["n_units"] == 3 and d["n_periods"] == 10
    assert d["pct_missing"] == 0.0
