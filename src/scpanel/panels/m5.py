"""M5 Walmart: store x department daily unit sales, 2011-2016.

10 stores x 7 departments = 70 units. Real retail, but only 3 states, so the
cross-sectional structure is dominated by a handful of very similar stores.
"""
from __future__ import annotations

import zipfile

import pandas as pd

from scpanel.panel import Panel
from scpanel.paths import RAW

ZIP = RAW / "m5" / "m5-forecasting-accuracy.zip"
SALES = "sales_train_evaluation.csv"
CALENDAR = "calendar.csv"


def load(min_daily_mean: float = 5.0) -> Panel:
    if not ZIP.exists():
        raise FileNotFoundError(f"{ZIP} missing -- run scripts/download_m5.py")

    with zipfile.ZipFile(ZIP) as z:
        with z.open(CALENDAR) as f:
            cal = pd.read_csv(f, usecols=["date", "d"])
        with z.open(SALES) as f:
            sales = pd.read_csv(f)

    id_cols = ["store_id", "dept_id", "state_id"]
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    agg = sales.groupby(["store_id", "dept_id", "state_id"], observed=True)[
        day_cols
    ].sum()

    wide = agg.T  # rows = d_1..d_N, columns = MultiIndex(store, dept, state)
    dates = cal.set_index("d")["date"].reindex(wide.index)
    wide.index = pd.DatetimeIndex(pd.to_datetime(dates.to_numpy()))
    wide = wide.sort_index()

    units = pd.DataFrame(
        {
            "store": [c[0] for c in wide.columns],
            "dept": [c[1] for c in wide.columns],
            "state": [c[2] for c in wide.columns],
        },
        index=[f"{c[0]}__{c[1]}" for c in wide.columns],
    )
    units.index.name = "unit"
    wide.columns = units.index

    keep = wide.columns[wide.mean() >= min_daily_mean]
    wide = wide[keep]
    units = units.loc[keep]

    # Christmas Day is a hard store closure across every unit: a structural zero
    # that no donor combination can explain and that breaks a log scale.
    wide = wide[~((wide.index.month == 12) & (wide.index.day == 25))]

    return Panel(name="m5", outcome="unit_sales", wide=wide, units=units)
