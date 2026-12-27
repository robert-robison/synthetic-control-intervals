"""Rossmann daily store sales, 2013-01-01 to 2015-07-31 -- a held-out panel.

Construction is fixed by PREREGISTRATION.md, written before this panel's false
positive rate was seen. Units are stores across Germany; the outcome is daily
sales.

Almost every store is closed on Sundays and on public holidays, so those dates
are dropped panel-wide rather than treated as structural zeros no donor could
explain. The index is then non-contiguous; the harness keys weekly seasonality
to the real calendar weekday, so that is safe.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scpanel.panel import Panel
from scpanel.paths import RAW

PATH = RAW / "rossmann" / "train.csv"


def load(min_coverage: float = 0.98, min_mean: float = 1000.0) -> Panel:
    if not PATH.exists():
        raise FileNotFoundError(f"missing {PATH} -- run scripts/download_rossmann.py")
    df = pd.read_csv(PATH, usecols=["Store", "Date", "Sales", "Open"],
                     parse_dates=["Date"], dtype={"Store": int})
    wide = df.pivot_table(index="Date", columns="Store", values="Sales", aggfunc="sum")
    is_open = df.pivot_table(index="Date", columns="Store", values="Open", aggfunc="max")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))
    is_open = is_open.reindex(wide.index)
    wide.index.name = "date"

    # Sundays, and any date on which more than half of the stores are closed.
    closed_share = 1.0 - is_open.fillna(0).mean(axis=1)
    drop = (wide.index.dayofweek == 6) | (closed_share > 0.5)
    wide = wide[~drop]

    # Zero sales count as missing (closures, refurbishments).
    wide = wide.mask(wide <= 0)
    keep = wide.columns[(wide.notna().mean() >= min_coverage) & (wide.mean() >= min_mean)]
    wide = wide[keep].interpolate(limit_direction="both", limit=3).dropna(axis=1)
    wide.columns = wide.columns.astype(str)

    units = pd.DataFrame({"mean_sales": wide.mean().to_numpy(),
                          "log_mean": np.log(wide.mean().to_numpy())}, index=wide.columns)
    units.index.name = "unit"
    return Panel(name="rossmann", outcome="daily_sales", wide=wide, units=units)
