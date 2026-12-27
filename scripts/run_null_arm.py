"""Phase 1 null arm: false positive rate at nominal 5%, with the panel fingerprint.

Reproduce everything with:

    uv run python scripts/run_null_arm.py --panel m5

Writes results/null_<panel>.csv (per-replicate) and results/null_<panel>.json
(headline numbers + fingerprint).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scpanel.fingerprint import panel_fingerprint, placebo_fingerprint
from scpanel.panels import load_panel
from scpanel.paths import RESULTS, ensure_dirs
from scpanel.placebo import PlaceboConfig, run_placebos

SEED = 20260904


def summarize(res: pd.DataFrame, alpha: float) -> dict:
    n = len(res)
    out = {
        "n_reps": n,
        "alpha": alpha,
        "fpr_pre_period_se": float(res["reject"].mean()),
        "mean_abs_effect_pct": float(res["effect_pct"].abs().mean()),
        "median_abs_effect_pct": float(res["effect_pct"].abs().median()),
        "mean_pre_fit_ratio": float(res["fit_ratio"].mean()),
        "mean_n_active_donors": float(res["n_active_donors"].mean()),
        "mean_se_pct_points": float(
            (100.0 * np.expm1(res["se"])).mean()
            if res["cfg_scale"].iloc[0] == "log"
            else res["se"].mean()
        ),
    }
    # Binomial CI on the FPR so we know when a gap between panels is real.
    se = np.sqrt(out["fpr_pre_period_se"] * (1 - out["fpr_pre_period_se"]) / n)
    out["fpr_ci95"] = [
        float(max(0.0, out["fpr_pre_period_se"] - 1.96 * se)),
        float(min(1.0, out["fpr_pre_period_se"] + 1.96 * se)),
    ]
    if "reject_block" in res:
        out["fpr_block_se"] = float(res["reject_block"].mean())
    if "reject_rank" in res:
        out["fpr_rank_test"] = float(res["reject_rank"].mean())
    if "reject_ppc" in res:
        out["fpr_ppc"] = float(res["reject_ppc"].mean())
        out["mean_se_ppc_over_se"] = float((res["se_ppc"] / res["se"]).mean())
    if "mcmc_att_rhat" in res:
        # Re-check the headline on fits whose chains actually converged, so the
        # rejection rate cannot be dismissed as a sampling artefact.
        ok = res["mcmc_att_rhat"] < 1.01
        out["mcmc_pct_converged"] = float(ok.mean())
        out["mcmc_mean_divergences"] = float(res["mcmc_divergences"].mean())
        out["mcmc_median_att_ess"] = float(res["mcmc_att_ess"].median())
        if ok.any():
            out["fpr_converged_only"] = float(res.loc[ok, "reject"].mean())
            out["fpr_ppc_converged_only"] = float(res.loc[ok, "reject_ppc"].mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="m5", help="favorita | m5 | eia930")
    ap.add_argument("--n-pre", type=int, default=180)
    ap.add_argument("--n-post", type=int, default=28)
    ap.add_argument("--n-donors", type=int, default=30)
    ap.add_argument("--n-treated", type=int, default=1)
    ap.add_argument("--n-reps", type=int, default=500)
    ap.add_argument("--scale", default="log", choices=["log", "level"])
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--no-rank", action="store_true", help="skip permutation test")
    ap.add_argument(
        "--estimator", default="nnls", choices=["nnls", "causalpy"],
        help="causalpy needs the [causalpy] extra and is ~1000x slower per fit",
    )
    ap.add_argument(
        "--interval", default="mu", choices=["mu", "ppc"],
        help="causalpy only: posterior of the conditional mean, or predictive",
    )
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--tune", type=int, default=1000)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--rep-start", type=int, default=0,
        help="fit only replicates [rep-start, rep-stop); every replicate's draws "
             "are still made, so parts merge (scripts/merge_parts.py) to the full run",
    )
    ap.add_argument("--rep-stop", type=int, default=None)
    ap.add_argument("--tag", default="",
                    help="names the output null_<tag>[_causalpy] instead of null_<panel>")
    args = ap.parse_args()

    ensure_dirs()
    t0 = time.time()
    print(f"loading panel {args.panel} ...", flush=True)
    panel = load_panel(args.panel)
    print("  " + json.dumps(panel.describe()), flush=True)

    fp = panel_fingerprint(panel)
    print("  fingerprint " + json.dumps({k: v for k, v in fp.items() if k != "panel"}))

    estimator = None
    tag = args.estimator
    if args.estimator == "causalpy":
        from scpanel.estimators import CausalPySC

        estimator = CausalPySC(
            alpha=args.alpha, draws=args.draws, tune=args.tune,
            chains=args.chains, interval=args.interval, random_seed=args.seed,
        )
        tag = "causalpy"  # both intervals now come out of the one run
        if not args.no_rank:
            print("  (permutation test disabled: too slow under MCMC)")
            args.no_rank = True

    cfg = PlaceboConfig(
        n_pre=args.n_pre,
        n_post=args.n_post,
        n_donors=args.n_donors,
        n_treated=args.n_treated,
        scale=args.scale,
        tau=0.0,
        n_reps=args.n_reps,
        alpha=args.alpha,
        rank_inference=not args.no_rank,
    )
    print(f"running {cfg.n_reps} null placebos ...", flush=True)
    stop = cfg.n_reps if args.rep_stop is None else args.rep_stop
    split = (args.rep_start, stop) != (0, cfg.n_reps)
    res = run_placebos(
        panel, cfg, seed=args.seed,
        progress_every=max(cfg.n_reps // 5, 1), estimator=estimator,
        reps=range(args.rep_start, stop) if split else None,
    )

    summary = summarize(res, args.alpha)
    fp.update(placebo_fingerprint(res))

    name = args.tag or args.panel
    stem = f"null_{name}" if tag == "nnls" else f"null_{name}_{tag}"
    if split:
        stem = f"{stem}.part{args.rep_start}-{stop}"
    res.to_csv(RESULTS / f"{stem}.csv", index=False)
    payload = {
        "panel": panel.describe(),
        "config": cfg.as_dict(),
        "seed": args.seed,
        "estimator": tag,
        "fingerprint": fp,
        "summary": summary,
        "runtime_sec": round(time.time() - t0, 1),
    }
    (RESULTS / f"{stem}.json").write_text(json.dumps(payload, indent=2))

    print("\n" + "=" * 62)
    print(f"NULL ARM  panel={args.panel}  estimator={tag}  tau=0  "
          f"nominal alpha={args.alpha:.0%}")
    print("=" * 62)
    lo, hi = summary["fpr_ci95"]
    label = "posterior CI      " if tag != "nnls" else "pre-period SE"
    print(f"  false positive rate ({label}) : {summary['fpr_pre_period_se']:.1%}"
          f"   [95% CI {lo:.1%}-{hi:.1%}]")
    if "fpr_block_se" in summary and tag == "nnls":
        print(f"  false positive rate (block SE)      : {summary['fpr_block_se']:.1%}")
    if "fpr_rank_test" in summary:
        print(f"  false positive rate (permutation)   : {summary['fpr_rank_test']:.1%}")
    if "fpr_ppc" in summary:
        print(f"  false positive rate (posterior pred) : {summary['fpr_ppc']:.1%}"
              f"   [ppc interval is {summary['mean_se_ppc_over_se']:.1f}x wider]")
    if "mcmc_pct_converged" in summary:
        print(f"  MCMC: {summary['mcmc_pct_converged']:.0%} of fits with ATT r-hat<1.01,"
              f" median ATT ESS {summary['mcmc_median_att_ess']:.0f},"
              f" mean {summary['mcmc_mean_divergences']:.1f} divergences")
        if "fpr_converged_only" in summary:
            print(f"    FPR on converged fits only          : "
                  f"{summary['fpr_converged_only']:.1%} (mu) / "
                  f"{summary['fpr_ppc_converged_only']:.1%} (ppc)")
    print(f"  p90 |placebo effect| (honest MDE)   : {fp['p90_abs_effect_pct']:.2f}%")
    print(f"  median |placebo effect|             : {summary['median_abs_effect_pct']:.2f}%")
    print(f"  pre-period gap AR(1)                : {fp['pre_gap_ar1']:.3f}")
    print(f"  mean pairwise corr (log, DOW out)   : {fp['mean_pairwise_corr']:.3f}")
    print(f"  PC1 variance share                  : {fp['pc1_share']:.3f}")
    print(f"  pre-fit tightness (rmse/sd)         : {summary['mean_pre_fit_ratio']:.3f}")
    print(f"  tail ratio p99/p50                  : {fp['tail_ratio_p99_p50']:.2f}")
    print(f"\n  wrote results/{stem}.{{csv,json}}  ({payload['runtime_sec']}s)")


if __name__ == "__main__":
    main()
