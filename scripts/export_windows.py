"""Export placebo windows to CSV so R packages see byte-identical data.

Reproduces run_placebos' replicate construction exactly -- same seed, same RNG
call order, so window / treated unit / donor pool match our Python arms
replicate for replicate. That makes the R comparison a head-to-head rather than
two separate studies.

    uv run python scripts/export_windows.py --panel favorita --n-reps 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scpanel.panels import load_panel  # noqa: E402
from scpanel.paths import RESULTS  # noqa: E402
from scpanel.placebo import _eligible  # noqa: E402

SEED = 20260904


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="favorita")
    ap.add_argument("--n-pre", type=int, default=180)
    ap.add_argument("--n-post", type=int, default=28)
    ap.add_argument("--n-donors", type=int, default=30)
    ap.add_argument("--n-treated", type=int, default=1,
                    help="treated units, combined by geometric mean as run_placebos does")
    ap.add_argument("--n-reps", type=int, default=100)
    ap.add_argument("--tag", default="",
                    help="names the output windows_<tag>.csv instead of windows_<panel>.csv")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--scale", choices=("log", "level"), default="log",
        help="log matches the Python/R arms; level is for Matched Markets, "
             "whose TBR sums geos and so must see the untransformed series.",
    )
    args = ap.parse_args()

    panel = load_panel(args.panel)
    y_all = panel.values
    t_total, _ = y_all.shape
    window = args.n_pre + args.n_post
    rng = np.random.default_rng(args.seed)

    frames = []
    for rep in range(args.n_reps):
        # identical RNG call order to run_placebos
        start = int(rng.integers(0, t_total - window + 1))
        block = y_all[start : start + window, :]
        ok = np.flatnonzero(_eligible(block))
        if ok.size < args.n_treated + 2:
            continue
        n_tr = min(args.n_treated, ok.size - 2)
        treated_idx = rng.choice(ok, size=n_tr, replace=False)
        pool = np.setdiff1d(ok, treated_idx)
        n_don = int(min(args.n_donors, pool.size))
        donor_idx = rng.choice(pool, size=n_don, replace=False)

        # The draws above are identical either way -- the transform is applied
        # after sampling, so a level export sees byte-identical windows.
        # Geometric mean of the treated units, as run_placebos builds it; the
        # level export carries the same series in levels.
        tr = block[:, treated_idx]
        treated = tr[:, 0] if n_tr == 1 else np.exp(np.log(tr).mean(axis=1))
        donors = block[:, donor_idx]
        if args.scale == "log":
            treated, donors = np.log(treated), np.log(donors)
        df = pd.DataFrame(donors, columns=[f"x{i}" for i in range(n_don)])
        df.insert(0, "y", treated)
        df.insert(0, "t", np.arange(window))
        df.insert(0, "rep", rep)
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    suffix = "" if args.scale == "log" else f"_{args.scale}"
    path = RESULTS / f"windows_{args.tag or args.panel}{suffix}.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path}: {out['rep'].nunique()} reps x {window} rows, "
          f"{sum(c.startswith('x') for c in out.columns)} donors")


if __name__ == "__main__":
    main()
