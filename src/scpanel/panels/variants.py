"""Alternative aggregations of the source datasets, as additional panels.

Three panels cannot identify a regression of outcomes on six fingerprint
dimensions. But the aggregation level of a dataset is effectively a dial on its
fingerprint: aggregating up averages away idiosyncratic noise so the common
factor dominates more (M5 goes from PC1 0.38 at store x dept to 0.51 at
state x dept), and slicing within a single product family pushes the other way
(Favorita drops from 0.81 to 0.61). Between them the two retail datasets span
PC1 0.38-0.90, against 0.38-0.81 for the three headline panels.

EIA-930 has no aggregation hierarchy but reports several series per balancing
authority, and net generation and interchange behave nothing like demand.

These are not independent panels -- they are re-cuts of the same transactions,
so a regression over them overstates its own confidence. They are useful for
tracing the *shape* of a relationship across a wide range of a predictor, which
three points cannot do, and the synthetic panels remain the way to identify a
channel causally.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

from scpanel.panel import Panel
from scpanel.panels.eia930 import DATE, YEARS
from scpanel.paths import RAW

MIN_UNITS = 8
MIN_COVERAGE = 0.98


def _finish(name: str, outcome: str, wide: pd.DataFrame) -> Panel:
    """Apply the same screens the headline loaders use."""
    wide = wide.sort_index()
    wide = wide[~((wide.index.month == 12) & (wide.index.day == 25))]
    wide = wide.mask(wide <= 0)
    keep = wide.columns[wide.notna().mean() >= MIN_COVERAGE]
    wide = wide[keep].interpolate(limit_direction="both", limit=3).dropna(axis=1)
    wide.columns = [str(c) for c in wide.columns]
    if wide.shape[1] < MIN_UNITS:
        raise ValueError(f"{name}: only {wide.shape[1]} units survive screening")
    units = pd.DataFrame(index=pd.Index(wide.columns, name="unit"))
    return Panel(name=name, outcome=outcome, wide=wide.astype(float), units=units)


def _favorita_raw() -> pd.DataFrame:
    path = RAW / "favorita" / "train.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing -- run scripts/download_favorita.py")
    df = pd.read_csv(
        path, usecols=["date", "store_nbr", "family", "sales"], parse_dates=["date"]
    )
    meta = pd.read_csv(RAW / "favorita" / "stores.csv").set_index("store_nbr")
    df["city"] = df.store_nbr.map(meta.city)
    df["cluster"] = df.store_nbr.map(meta.cluster)
    df["state"] = df.store_nbr.map(meta.state)
    return df


def favorita_by(level: str, family: str | None = None) -> Panel:
    df = _favorita_raw()
    tag = level if family is None else f"{level}[{family}]"
    if family is not None:
        df = df[df.family == family]
    wide = df.groupby(["date", level], observed=True)["sales"].sum().unstack(level)
    return _finish(f"favorita:{tag}", "sales", wide)


def _m5_raw() -> tuple[pd.DataFrame, pd.DatetimeIndex, list[str]]:
    zp = RAW / "m5" / "m5-forecasting-accuracy.zip"
    if not zp.exists():
        raise FileNotFoundError(f"{zp} missing -- run scripts/download_m5.py")
    with zipfile.ZipFile(zp) as z:
        cal = pd.read_csv(io.BytesIO(z.read("calendar.csv")), usecols=["date", "d"])
        sales = pd.read_csv(io.BytesIO(z.read("sales_train_evaluation.csv")))
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    dates = pd.DatetimeIndex(
        pd.to_datetime(cal.set_index("d")["date"].reindex(day_cols).to_numpy())
    )
    return sales, dates, day_cols


def m5_by(*keys: str) -> Panel:
    sales, dates, day_cols = _m5_raw()
    agg = sales.groupby(list(keys), observed=True)[day_cols].sum().T
    agg.index = dates
    agg.columns = [
        "__".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in agg.columns
    ]
    return _finish(f"m5:{'_x_'.join(keys)}", "unit_sales", agg)


def eia930_series(column: str) -> Panel:
    """Same balancing authorities, a different reported series."""
    from scpanel.panels.eia930 import BA, DIR

    frames = []
    for y in YEARS:
        for half in ("half1", "half2"):
            path = DIR / f"eia930-{y}{half}.zip"
            if not path.exists():
                raise FileNotFoundError(f"{path} missing -- run scripts/download_eia930.py")
            with zipfile.ZipFile(path) as z:
                name = next(n for n in z.namelist() if n.endswith("-balance.csv"))
                with z.open(name) as f:
                    d = pd.read_csv(
                        io.TextIOWrapper(f, encoding="utf-8", errors="replace"),
                        usecols=[BA, DATE, column], thousands=",",
                    )
            d[column] = pd.to_numeric(d[column], errors="coerce")
            d[DATE] = pd.to_datetime(d[DATE], format="%m/%d/%Y", errors="coerce")
            frames.append(d.dropna(subset=[DATE]))
    daily = pd.concat(frames, ignore_index=True)
    wide = daily.pivot_table(index=DATE, columns=BA, values=column, aggfunc="sum")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))
    wide.index.name = "date"
    slug = column.split("(")[0].strip().lower().replace(" ", "_")
    return _finish(f"eia930:{slug}", column, wide)


VARIANTS = {
    "favorita:store": lambda: favorita_by("store_nbr"),
    "favorita:family": lambda: favorita_by("family"),
    "favorita:city": lambda: favorita_by("city"),
    "favorita:cluster": lambda: favorita_by("cluster"),
    "favorita:state": lambda: favorita_by("state"),
    "favorita:store_grocery": lambda: favorita_by("store_nbr", family="GROCERY I"),
    "favorita:store_beverages": lambda: favorita_by("store_nbr", family="BEVERAGES"),
    "m5:store_x_dept": lambda: m5_by("store_id", "dept_id"),
    "m5:store_x_cat": lambda: m5_by("store_id", "cat_id"),
    "m5:state_x_dept": lambda: m5_by("state_id", "dept_id"),
    "m5:store_x_state": lambda: m5_by("store_id", "state_id"),
    "eia930:demand": lambda: eia930_series("Demand (MW)"),
    "eia930:net_generation": lambda: eia930_series("Net Generation (MW)"),
    "eia930:demand_forecast": lambda: eia930_series("Demand Forecast (MW)"),
}


def load_variant(name: str) -> Panel:
    try:
        return VARIANTS[name]()
    except KeyError:
        raise KeyError(f"unknown variant {name!r}; have {sorted(VARIANTS)}") from None
