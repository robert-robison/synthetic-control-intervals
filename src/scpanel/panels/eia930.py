"""EIA-930 daily electricity demand by balancing authority, 2016-2019.

Deliberately the "easy" panel: demand is weather- and calendar-driven, units are
large and smooth, and the donor pool shares national seasonality.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

from scpanel.panel import Panel
from scpanel.paths import RAW

DIR = RAW / "eia930"
YEARS = (2016, 2017, 2018, 2019)
DEMAND = "Demand (MW)"
BA = "Balancing Authority"
DATE = "Data Date"


def _read_half(path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("-balance.csv"))
        with z.open(name) as f:
            df = pd.read_csv(
                io.TextIOWrapper(f, encoding="utf-8", errors="replace"),
                usecols=[BA, DATE, DEMAND],
                thousands=",",
            )
    df[DEMAND] = pd.to_numeric(df[DEMAND], errors="coerce")
    df[DATE] = pd.to_datetime(df[DATE], format="%m/%d/%Y", errors="coerce")
    df = df.dropna(subset=[DATE])
    return df.groupby([DATE, BA], observed=True)[DEMAND].sum().reset_index()


def load(min_coverage: float = 0.995, min_mean_mw: float = 500.0) -> Panel:
    paths = [DIR / f"eia930-{y}{h}.zip" for y in YEARS for h in ("half1", "half2")]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"missing {missing} -- run scripts/download_eia930.py"
        )

    daily = pd.concat([_read_half(p) for p in paths], ignore_index=True)
    wide = daily.pivot_table(
        index=DATE, columns=BA, values=DEMAND, aggfunc="sum"
    ).sort_index()

    full = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    wide = wide.reindex(full)
    wide.index.name = "date"

    wide = wide.mask(wide <= 0)
    coverage = wide.notna().mean()
    scale = wide.mean()
    keep = wide.columns[(coverage >= min_coverage) & (scale >= min_mean_mw)]
    wide = wide[keep]
    # Sparse residual gaps only (<=0.5% by construction): interpolate so the
    # placebo windows are dense.
    wide = wide.interpolate(limit_direction="both", limit=3).dropna(axis=1)

    units = pd.DataFrame(
        {"mean_mw": wide.mean().to_numpy(), "log_mean": np.log(wide.mean().to_numpy())},
        index=wide.columns,
    )
    units.index.name = "unit"
    return Panel(name="eia930", outcome="demand_mwh", wide=wide, units=units)
