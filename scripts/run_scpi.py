"""scpi (Cattaneo, Feng, Palomba & Titiunik) on the exported placebo windows.

The principled prior-art answer to "an SC interval must carry both the weight
uncertainty and the post-period error" (Cattaneo, Feng & Titiunik 2021). Run
here on the estimand every other arm reports -- the post-period *average* --
via scdataMulti(effect="unit"), which averages post-treatment outcomes per
treated unit.

The call is fixed by PREREGISTRATION.md and written down before the first full
run:
  - simplex weights (the package default, and the same constraint as our NNLS);
  - u_alpha = e_alpha = 0.025, so the combined interval targets 95%: scpi's
    prediction interval covers with probability at least 1 - u_alpha - e_alpha;
  - e_method left at its default "all", which returns three out-of-sample
    bounds. "gaussian" (conditional sub-Gaussian bounds, listed first by the
    package) is the pre-registered primary; "ls" and "qreg" are recorded too;
  - every other option at its package default (u_missp=True, u_sigma="HC1",
    sims=200, cointegrated_data=False). cores=1 only so parallel panels do not
    oversubscribe the machine; it does not change the result.

The interval is for the synthetic (counterfactual) average, so the effect
interval is the observed post-period average minus it, and the test rejects
when the observed average falls outside. Width is the same either way.

    uv run python scripts/run_scpi.py --panel favorita --n-reps 500
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scpanel.paths import RESULTS  # noqa: E402

N_PRE, N_POST = 180, 28  # defaults; --n-pre/--n-post override
METHODS = ("gaussian", "ls", "qreg")
SEED = 20260904


def run_one(d: pd.DataFrame, xcols: list[str]) -> dict:
    from scpi_pkg.scdataMulti import scdataMulti
    from scpi_pkg.scpi import scpi

    t = d["t"].to_numpy()
    long = pd.concat(
        [pd.DataFrame({"id": "treated", "t": t, "y": d["y"].to_numpy(),
                       "tr": (t >= N_PRE).astype(int)})]
        + [pd.DataFrame({"id": c, "t": t, "y": d[c].to_numpy(), "tr": 0}) for c in xcols],
        ignore_index=True,
    )
    sd = scdataMulti(long, id_var="id", time_var="t", outcome_var="y",
                     treatment_var="tr", effect="unit", verbose=False)
    res = scpi(sd, w_constr={"name": "simplex"}, u_alpha=0.025, e_alpha=0.025,
               cores=1, verbose=False)

    y_post = float(d.loc[d["t"] >= N_PRE, "y"].mean())
    synth = float(res.Y_post_fit.iloc[0, 0])
    row = {"att": y_post - synth, "y_post": y_post, "synth": synth,
           "failed_sims_lb": float(res.failed_sims.loc["lb"].iloc[0]),
           "failed_sims_ub": float(res.failed_sims.loc["ub"].iloc[0])}
    for m in METHODS:
        ci = getattr(res, f"CI_all_{m}")
        lo, hi = float(ci["Lower"].iloc[0]), float(ci["Upper"].iloc[0])
        row[f"lo_{m}"], row[f"hi_{m}"] = y_post - hi, y_post - lo
        row[f"width_{m}"] = hi - lo
        row[f"reject_{m}"] = bool(y_post < lo or y_post > hi)
    return row


def main() -> None:
    global N_PRE, N_POST  # run_one and _long read the window geometry
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="favorita")
    ap.add_argument("--n-pre", type=int, default=N_PRE)
    ap.add_argument("--n-post", type=int, default=N_POST)
    ap.add_argument("--n-reps", type=int, default=500)
    ap.add_argument("--rep-start", type=int, default=0)
    ap.add_argument("--rep-stop", type=int, default=None)
    args = ap.parse_args()
    N_PRE, N_POST = args.n_pre, args.n_post
    warnings.filterwarnings("ignore")

    dat = pd.read_csv(RESULTS / f"windows_{args.panel}.csv", engine="pyarrow")
    xcols = [c for c in dat.columns if c.startswith("x")]
    stop = args.n_reps if args.rep_stop is None else args.rep_stop
    reps = [r for r in sorted(dat["rep"].unique())[: args.n_reps] if args.rep_start <= r < stop]

    rows, t0 = [], time.time()
    for i, rep in enumerate(reps):
        # scpi simulates the in-sample uncertainty with numpy's global RNG.
        np.random.seed(SEED + int(rep))
        try:
            # Replicates with fewer eligible donors are padded with all-NaN
            # columns in the wide export. Drop them, per replicate.
            d = dat[dat["rep"] == rep]
            r = run_one(d, [c for c in xcols if d[c].notna().all()])
        except Exception as exc:  # noqa: BLE001 -- record the failure, keep going
            print(f"  rep {rep} failed: {type(exc).__name__}: {exc}", flush=True)
            r = {}
        rows.append({"rep": int(rep), **r})
        if (i + 1) % 25 == 0:
            print(f"  {args.panel} {i + 1}/{len(reps)}  {time.time() - t0:.0f}s", flush=True)

    out = pd.DataFrame(rows)
    dest = RESULTS / f"scpi_{args.panel}.csv"
    if (args.rep_start, stop) != (0, args.n_reps):
        dest = dest.with_suffix(f".part{args.rep_start}-{stop}.csv")
    out.to_csv(dest, index=False)
    ok = out.get("reject_gaussian", pd.Series(dtype=float)).notna()
    for m in METHODS:
        col = f"reject_{m}"
        if col in out:
            w = out[f"width_{m}"].dropna()
            print(f"{args.panel:<9} {m:<9} n={int(ok.sum())}  FPR={out.loc[ok, col].mean():6.1%}"
                  f"  width={w.mean():.4f}  (lift {np.exp(w.mean() / 2) - 1:.1%})")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
