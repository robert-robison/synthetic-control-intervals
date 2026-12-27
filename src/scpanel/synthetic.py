"""Synthetic panels with a tunable common factor.

Used for tests, and as a control condition: `rho` directly sets how
cross-correlated units are, which is the property the central hypothesis says
drives false positives.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scpanel.panel import Panel


def make_panel(
    n_units: int = 20,
    n_periods: int = 400,
    rho: float = 0.0,
    idio_sd: float = 0.3,
    seed: int = 0,
    name: str = "synth",
) -> Panel:
    """Log-normal units sharing a common factor with variance share `rho`."""
    rng = np.random.default_rng(seed)
    common = rng.normal(size=(n_periods, 1))
    idio = rng.normal(size=(n_periods, n_units))
    logs = 5.0 + np.sqrt(rho) * common + np.sqrt(1 - rho) * idio_sd * idio
    idx = pd.date_range("2015-01-01", periods=n_periods, freq="D")
    cols = [f"u{i}" for i in range(n_units)]
    wide = pd.DataFrame(np.exp(logs), index=idx, columns=cols)
    units = pd.DataFrame(index=pd.Index(cols, name="unit"))
    return Panel(name=name, outcome="y", wide=wide, units=units)
