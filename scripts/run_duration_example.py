"""Does running a shorter test rescue Matched Markets? (Implications, Fig. 1 prose)

The planning example in the abstract needs TBR's false positive rate *and* its
power at a 10% lift, at more than one test duration. Power here is NOT derived
from the null arm: TBR refits its regression on the pre-period and the interval
is on the cumulative effect, so the lift is injected into the treated series and
the whole thing refit, which is the honest version.

Same exported windows as every other arm, so this is the same 100 replicates the
32% figure in Table 1 comes from.

    uv run python scripts/run_duration_example.py --panel favorita

Writes results/duration_example_<panel>.{csv,json}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from matched_markets.methodology.tbr import TBR  # noqa: E402
from scpanel.paths import RESULTS, ensure_dirs  # noqa: E402

N_PRE = 180
ALPHA = 0.05


def _relative_interval(d: pd.DataFrame, xcols: list[str], n_post: int, tau: float):
    """TBR's cumulative-effect interval, as a fraction of the counterfactual."""
    d = d[d["t"] < N_PRE + n_post]
    t = d["t"].to_numpy()
    y = d["y"].to_numpy(float).copy()
    y[t >= N_PRE] *= 1.0 + tau  # step lift on the treated series only

    dates = pd.to_datetime("2020-01-01") + pd.to_timedelta(t, "D")
    period = np.where(t < N_PRE, 0, 1)
    frames = [pd.DataFrame({"date": dates, "geo": 0, "group": 2,
                            "period": period, "response": y})]
    for i, c in enumerate(xcols):
        frames.append(pd.DataFrame({"date": dates, "geo": i + 1, "group": 1,
                                    "period": period, "response": d[c].to_numpy()}))
    long = pd.concat(frames, ignore_index=True).set_index("date")

    tbr = TBR(use_cooldown=False)
    tbr.fit(long, target="response")
    s = tbr.summary(level=1 - ALPHA, tails=2, report="last").iloc[0]

    cf = float(y[t >= N_PRE].sum()) - float(s["estimate"])
    if not np.isfinite(cf) or cf <= 0:
        raise ValueError("non-positive cumulative counterfactual")
    return float(s["lower"]) / cf, float(s["upper"]) / cf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="favorita")
    ap.add_argument("--n-reps", type=int, default=100)
    ap.add_argument("--durations", type=int, nargs="+", default=[7, 14, 21, 28])
    ap.add_argument("--lift", type=float, default=0.10)
    args = ap.parse_args()

    ensure_dirs()
    dat = pd.read_csv(RESULTS / f"windows_{args.panel}_level.csv")
    xcols = [c for c in dat.columns if c.startswith("x")]
    reps = sorted(dat["rep"].unique())[: args.n_reps]

    rows = []
    for n_post in args.durations:
        out = {}
        for tau in (0.0, args.lift):
            lo, hi = [], []
            for r in reps:
                try:
                    a, b = _relative_interval(dat[dat["rep"] == r], xcols, n_post, tau)
                except Exception as exc:  # noqa: BLE001 -- record, never swallow
                    print(f"  n_post={n_post} tau={tau} rep {r} failed: {exc}")
                    continue
                lo.append(a)
                hi.append(b)
            lo, hi = np.asarray(lo), np.asarray(hi)
            out[tau] = (float(np.mean((lo > 0) | (hi < 0))), lo.size)
        fpr, n = out[0.0]
        pwr, _ = out[args.lift]
        rows.append({"panel": args.panel, "n_post": n_post, "n_reps": n,
                     "lift": args.lift, "fpr": fpr, "power": pwr,
                     "power_over_fpr": pwr / fpr if fpr else np.nan})
        print(f"n_post={n_post:2d}  n={n:3d}  FPR={fpr:5.1%}  "
              f"power@{args.lift:.0%}={pwr:5.1%}  ratio={rows[-1]['power_over_fpr']:.2f}")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"duration_example_{args.panel}.csv", index=False)
    (RESULTS / f"duration_example_{args.panel}.json").write_text(
        json.dumps({"config": vars(args), "rows": rows}, indent=2)
    )
    print(f"\nwrote results/duration_example_{args.panel}.{{csv,json}}")


if __name__ == "__main__":
    main()
