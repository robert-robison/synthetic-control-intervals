"""Does the fingerprint predict miscalibration, across many panels?

Three panels cannot identify a regression on several fingerprint dimensions.
Alternative aggregations of the same sources span the predictor range far
better -- PC1 share runs 0.38-0.90 across them against 0.38-0.81 for the three
headline panels -- because aggregation level is effectively a dial on the
fingerprint.

This runs the cheap arms only (NNLS pre-period SE, block SE, and the
permutation test with its inverted interval), which cost seconds per panel, so
the relationship can be traced before committing to the MCMC arms.

The panels are re-cuts of the same transactions, so they are not independent and
a regression over them overstates its confidence. It identifies the shape of a
relationship, not a p-value.

    uv run python scripts/run_panel_sweep.py

Writes results/panel_sweep.{csv,json}.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scpanel.fingerprint import panel_fingerprint, placebo_fingerprint  # noqa: E402
from scpanel.panels import load_panel  # noqa: E402
from scpanel.panels.variants import VARIANTS  # noqa: E402
from scpanel.paths import RESULTS, ensure_dirs  # noqa: E402
from scpanel.placebo import PlaceboConfig, run_placebos  # noqa: E402

SEED = 20260904


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-reps", type=int, default=500)
    ap.add_argument("--n-pre", type=int, default=180)
    ap.add_argument("--n-post", type=int, default=28)
    ap.add_argument("--n-donors", type=int, default=30)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    ensure_dirs()
    rows = []
    for name in VARIANTS:
        t0 = time.time()
        try:
            panel = load_panel(name)
        except Exception as exc:  # a variant may not survive screening
            print(f"  {name}: SKIPPED ({type(exc).__name__}: {exc})", flush=True)
            continue
        fp = panel_fingerprint(panel)
        cfg = PlaceboConfig(
            n_pre=args.n_pre, n_post=args.n_post,
            n_donors=min(args.n_donors, panel.n_units - 2),
            n_reps=args.n_reps, rank_inference=True,
        )
        res = run_placebos(panel, cfg, seed=args.seed)
        fp.update(placebo_fingerprint(res))
        half = ((res["ci_high"] - res["ci_low"]) / 2).mean()
        rank_half = (res["ci_width_rank"] / 2).dropna()
        rows.append({
            "panel": name,
            "n_units": panel.n_units,
            "n_donors": cfg.n_donors,
            "pc1_share": fp["pc1_share"],
            "mean_pairwise_corr": fp["mean_pairwise_corr"],
            "variance_ratio_28": fp["variance_ratio_28"],
            "unit_noise_sd": fp["unit_noise_sd"],
            "size_dispersion": fp["size_dispersion"],
            "pre_gap_ar1": fp["pre_gap_ar1"],
            "gap_vr": float(res["gap_vr"].mean()),
            # The factor the naive SE is short by: what a correction must supply.
            "true_inflation": float(res["att"].std(ddof=1) / res["se"].mean()),
            "fpr_pre_period_se": float(res["reject"].mean()),
            "fpr_block_se": float(res["reject_block"].mean()),
            "fpr_hac": float(res["reject_hac"].mean()),
            "fpr_permutation": float(res["reject_rank"].mean()),
            "mde_nnls_pct": float(100 * np.expm1(half)),
            "mde_permutation_pct": float(100 * np.expm1(rank_half.mean()))
            if len(rank_half) else np.nan,
            "p90_abs_effect_pct": fp["p90_abs_effect_pct"],
            "secs": round(time.time() - t0),
        })
        r = rows[-1]
        print(f"  {name:26s} n={r['n_units']:3d} PC1={r['pc1_share']:.3f} "
              f"VR28={r['variance_ratio_28']:5.1f} FPR={r['fpr_pre_period_se']:.1%} "
              f"MDE={r['mde_nnls_pct']:5.1f}%  ({r['secs']}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "panel_sweep.csv", index=False)
    (RESULTS / "panel_sweep.json").write_text(json.dumps(rows, indent=2))
    print(f"\n{len(df)} panels; wrote results/panel_sweep.{{csv,json}}")


if __name__ == "__main__":
    main()
