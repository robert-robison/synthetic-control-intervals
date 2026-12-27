"""Common panel container.

A Panel is a dense (T x N) matrix of a single daily outcome, plus unit metadata.
Every downstream component (fingerprint, placebo harness, estimators) sees only
this interface, so panels are interchangeable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Panel:
    name: str
    outcome: str
    wide: pd.DataFrame  # index = DatetimeIndex (daily), columns = unit ids
    units: pd.DataFrame  # index = unit id, arbitrary metadata columns

    def __post_init__(self) -> None:
        if not isinstance(self.wide.index, pd.DatetimeIndex):
            raise TypeError("Panel.wide must be indexed by a DatetimeIndex")
        if not self.wide.index.is_monotonic_increasing:
            raise ValueError("Panel.wide index must be sorted ascending")
        self.wide = self.wide.astype("float64")

    @property
    def n_periods(self) -> int:
        return self.wide.shape[0]

    @property
    def n_units(self) -> int:
        return self.wide.shape[1]

    @property
    def values(self) -> np.ndarray:
        return self.wide.to_numpy()

    def describe(self) -> dict:
        v = self.values
        return {
            "panel": self.name,
            "outcome": self.outcome,
            "n_units": self.n_units,
            "n_periods": self.n_periods,
            "start": str(self.wide.index[0].date()),
            "end": str(self.wide.index[-1].date()),
            "pct_missing": float(np.isnan(v).mean()),
            "pct_nonpositive": float(np.nanmean(v <= 0)),
        }

    def to_parquet(self, path) -> None:
        self.wide.to_parquet(path)
        self.units.to_parquet(str(path).replace(".parquet", ".units.parquet"))

    @classmethod
    def from_parquet(cls, path, name: str, outcome: str) -> "Panel":
        wide = pd.read_parquet(path)
        units = pd.read_parquet(str(path).replace(".parquet", ".units.parquet"))
        return cls(name=name, outcome=outcome, wide=wide, units=units)
