"""CTA 'L' daily station entries, 2010-2019 -- a held-out panel.

Construction is fixed by PREREGISTRATION.md, written before this panel's false
positive rate was seen. Units are rail stations; the outcome is daily entries,
i.e. foot traffic across a metro area's geography.

2020 onward is excluded: the COVID collapse is a system-wide break outside the
scope of a geo experiment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scpanel.panel import Panel
from scpanel.paths import RAW

PATH = RAW / "cta" / "cta_L_daily_entries.csv"
START, END = "2010-01-01", "2019-12-31"


def load(min_coverage: float = 0.99, min_mean: float = 500.0) -> Panel:
    if not PATH.exists():
        raise FileNotFoundError(f"missing {PATH} -- run scripts/download_cta.py")
    df = pd.read_csv(PATH, usecols=["station_id", "date", "rides"])
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    df = df[(df["date"] >= START) & (df["date"] <= END)]
    # For 41 days in Jul-Aug 2011 the export carries two slightly different
    # counts for the same station and day (e.g. 2,021 and 2,017) -- two versions
    # of one number. Summing would double the day; average them instead.
    wide = df.pivot_table(index="date", columns="station_id", values="rides", aggfunc="mean")
    wide = wide.reindex(pd.date_range(START, END, freq="D"))
    wide.index.name = "date"

    # Christmas Day dropped panel-wide, as for the retail panels.
    wide = wide[~((wide.index.month == 12) & (wide.index.day == 25))]

    # Zero or missing days count as missing (closures, renovations).
    wide = wide.mask(wide <= 0)
    keep = wide.columns[(wide.notna().mean() >= min_coverage) & (wide.mean() >= min_mean)]
    wide = wide[keep].interpolate(limit_direction="both", limit=3).dropna(axis=1)
    wide.columns = wide.columns.astype(str)

    units = pd.DataFrame({"mean_rides": wide.mean().to_numpy(),
                          "log_mean": np.log(wide.mean().to_numpy())}, index=wide.columns)
    units.index.name = "unit"
    return Panel(name="cta", outcome="daily_entries", wide=wide, units=units)
