"""Group-matched Abadie permutation for the multi-treated sweep cells.

Replays the harness's replicate draws exactly (same seed, same RNG call order
as run_placebos and export_windows), so replicate k here is the same window,
treated group and donor pool as everywhere else. Placebo groups come from a
separate generator per replicate, which leaves the harness draws untouched.

    uv run python scripts/run_group_permutation.py --panel cta --n-treated 3 \
        --n-post 28 --n-donors 30 --tag cta-D28-d30-t3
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
from scpanel.placebo import _eligible, _rmspe_ratio, group_rank_test  # noqa: E402

SEED = 20260904


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--n-pre", type=int, default=180)
    ap.add_argument("--n-post", type=int, default=28)
    ap.add_argument("--n-donors", type=int, default=30)
    ap.add_argument("--n-treated", type=int, required=True)
    ap.add_argument("--n-reps", type=int, default=500)
    ap.add_argument("--n-groups", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    y = load_panel(args.panel).values
    t_total = y.shape[0]
    window = args.n_pre + args.n_post
    rng = np.random.default_rng(SEED)
    rows = []
    for rep in range(args.n_reps):
        # identical RNG call order to run_placebos
        start = int(rng.integers(0, t_total - window + 1))
        block = y[start : start + window, :]
        ok = np.flatnonzero(_eligible(block))
        if ok.size < args.n_treated + 2:
            continue
        n_tr = min(args.n_treated, ok.size - 2)
        treated_idx = rng.choice(ok, size=n_tr, replace=False)
        pool = np.setdiff1d(ok, treated_idx)
        n_don = int(min(args.n_donors, pool.size))
        donor_idx = rng.choice(pool, size=n_don, replace=False)

        units_s = np.log(block[:, np.concatenate([treated_idx, donor_idx])])
        treated_cols = np.arange(n_tr)
        # The plain treated-vs-donors fit, kept to check this replay against
        # the harness's own ATT for the same replicate.
        _, _, post_gap = _rmspe_ratio(units_s[:, treated_cols].mean(axis=1),
                                      units_s[:, n_tr:], args.n_pre)
        res = group_rank_test(units_s, treated_cols, args.n_pre, args.alpha,
                              np.random.default_rng([SEED, rep, 7]), args.n_groups)
        rows.append({"rep": rep, "att": float(post_gap.mean()), **res})
    out = pd.DataFrame(rows)
    dest = RESULTS / f"grouprank_{args.tag}.csv"
    out.to_csv(dest, index=False)
    print(f"{args.tag}: n={len(out)} FPR(group)={out['reject_rank_group'].mean():.1%} wrote {dest}")


if __name__ == "__main__":
    main()
