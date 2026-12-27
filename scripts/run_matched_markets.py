"""Google Matched Markets (Time Based Regression) on the exported placebo windows.

TBR aggregates geos into a control and a treatment group and regresses the
treatment total on the control total over the pre-period, then forecasts. Its
interval on the cumulative effect accounts for both parameter uncertainty and
observation noise (Kerman 2017, eqn 5), which is the decomposition CausalPy's
default interval drops.

TBR is a *levels* method -- it sums geos -- so it reads windows_<panel>_level.csv
rather than the log export the other arms use. The draws are identical; only
the transform differs.

    uv run python scripts/run_matched_markets.py --panel favorita --n-reps 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from matched_markets.methodology.tbr import TBR  # noqa: E402
from scpanel.paths import RESULTS  # noqa: E402

N_PRE, N_POST = 180, 28  # defaults; --n-pre/--n-post override
ALPHA = 0.05


def _long(d: pd.DataFrame, xcols: list[str]) -> pd.DataFrame:
    """One row per (geo, date). Treated geo is group 2, donors are group 1."""
    n = len(d)
    dates = pd.to_datetime("2020-01-01") + pd.to_timedelta(d["t"].to_numpy(), "D")
    period = np.where(d["t"].to_numpy() < N_PRE, 0, 1)
    frames = [
        pd.DataFrame(
            {"date": dates, "geo": 0, "group": 2, "period": period,
             "response": d["y"].to_numpy()}
        )
    ]
    for i, c in enumerate(xcols):
        frames.append(
            pd.DataFrame(
                {"date": dates, "geo": i + 1, "group": 1, "period": period,
                 "response": d[c].to_numpy()}
            )
        )
    out = pd.concat(frames, ignore_index=True)
    assert len(out) == n * (len(xcols) + 1)
    return out.set_index("date")


def run_one(d: pd.DataFrame, xcols: list[str]) -> dict:
    tbr = TBR(use_cooldown=False)
    tbr.fit(_long(d, xcols), target="response")
    s = tbr.summary(level=1 - ALPHA, tails=2, report="last").iloc[0]

    # Cumulative treated response actually observed in the test window.
    post = d.loc[d["t"] >= N_PRE, "y"].to_numpy()
    obs_cum = float(post.sum())
    # Counterfactual = observed minus the estimated cumulative effect.
    cf_cum = obs_cum - float(s["estimate"])
    if not np.isfinite(cf_cum) or cf_cum <= 0:
        raise ValueError("non-positive cumulative counterfactual")

    lo_rel, hi_rel = float(s["lower"]) / cf_cum, float(s["upper"]) / cf_cum
    # Put the interval on the log scale the other arms report, so widths and
    # the implied detectable lift are directly comparable.
    lo_log, hi_log = np.log1p(lo_rel), np.log1p(hi_rel)
    return {
        "att": float(np.log1p(float(s["estimate"]) / cf_cum)),
        "delta": float(s["estimate"]),
        "cf_cum": cf_cum,
        "lo": lo_log,
        "hi": hi_log,
        "width": hi_log - lo_log,
        "reject": bool(lo_rel > 0 or hi_rel < 0),
    }


def main() -> None:
    global N_PRE, N_POST  # run_one and _long read the window geometry
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="favorita")
    ap.add_argument("--n-pre", type=int, default=N_PRE)
    ap.add_argument("--n-post", type=int, default=N_POST)
    ap.add_argument("--n-reps", type=int, default=100)
    args = ap.parse_args()
    N_PRE, N_POST = args.n_pre, args.n_post

    path = RESULTS / f"windows_{args.panel}_level.csv"
    dat = pd.read_csv(path, engine="pyarrow")
    xcols = [c for c in dat.columns if c.startswith("x")]

    rows = []
    for rep in sorted(dat["rep"].unique())[: args.n_reps]:
        d = dat[dat["rep"] == rep]
        try:
            # Replicates with fewer eligible donors are padded with all-NaN
            # columns in the wide export. Drop them, per replicate.
            r = run_one(d, [c for c in xcols if d[c].notna().all()])
        except Exception as exc:  # noqa: BLE001 -- record, never swallow
            print(f"  rep {rep} failed: {type(exc).__name__}: {exc}")
            r = {k: np.nan for k in
                 ("att", "delta", "cf_cum", "lo", "hi", "width")} | {"reject": np.nan}
        rows.append({"rep": int(rep), **r})

    out = pd.DataFrame(rows)
    dest = RESULTS / f"matched_markets_{args.panel}.csv"
    out.to_csv(dest, index=False)
    ok = out["reject"].notna()
    w = out["width"].dropna()
    print(
        f"{args.panel:<9} n={int(ok.sum()):<4} FPR={out.loc[ok,'reject'].mean():6.1%}"
        f"  mean CI width={w.mean():.4f}  (as % lift: {np.exp(w.mean()/2)-1:.1%})"
    )


if __name__ == "__main__":
    main()
