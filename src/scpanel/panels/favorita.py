"""Corporacion Favorita: 54 stores x 22 cities, daily sales 2013-2017.

PRIMARY panel: real retail, real geography, and the 16 Apr 2016 Ecuador
earthquake as a genuine localized shock for a real-treatment case study.
"""
from __future__ import annotations

import pandas as pd

from scpanel.panel import Panel
from scpanel.paths import RAW

DIR = RAW / "favorita"
EARTHQUAKE = pd.Timestamp("2016-04-16")


def load(min_daily_mean: float = 100.0) -> Panel:
    train = DIR / "train.csv"
    if not train.exists():
        raise FileNotFoundError(
            f"{train} missing -- run scripts/download_favorita.py "
            "(needs Kaggle credentials)"
        )
    df = pd.read_csv(train, usecols=["date", "store_nbr", "sales"], parse_dates=["date"])
    wide = (
        df.groupby(["date", "store_nbr"], observed=True)["sales"]
        .sum()
        .unstack("store_nbr")
        .sort_index()
    )
    wide.columns = [f"store_{c}" for c in wide.columns]

    # Every store is closed on Christmas Day; drop rather than model the zero.
    wide = wide[~((wide.index.month == 12) & (wide.index.day == 25))]
    wide = wide.mask(wide <= 0)

    stores = DIR / "stores.csv"
    meta = pd.read_csv(stores).set_index("store_nbr")
    meta.index = [f"store_{i}" for i in meta.index]

    keep = wide.columns[(wide.mean() >= min_daily_mean) & (wide.notna().mean() >= 0.98)]
    wide = wide[keep].interpolate(limit_direction="both", limit=3).dropna(axis=1)
    units = meta.reindex(wide.columns)
    units.index.name = "unit"
    return Panel(name="favorita", outcome="store_sales", wide=wide, units=units)
