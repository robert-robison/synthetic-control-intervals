"""Bayesian arms that model the dependence, and the donor-free control.

The null arm established that every in-sample-residual SE is miscalibrated, and
the mechanism work established why: the gap carries a near-unit-root component.
Its lag-1 autocorrelation (0.16-0.60) predicts only a 1.2-1.9x inflation of the
28-day mean's variance, where 3.2-5.2x is observed -- an AR(1) would need rho of
0.86-0.998 to explain it. So the dependence is a random walk, not exponential
decay, and the model has to have a permanent component.

Two arms follow from that:

  local_level -- random-walk level + weekly seasonality (+ donors). Its first
                 difference is MA(1), which is what the data actually shows.
  ar1         -- stationary AR(1) errors + intercept (+ donors). The stationary
                 comparison; it can only fit exponential decay.

`--no-donors` swaps the donor term out while holding the state structure,
priors, and predictive interval fixed, which isolates what donors contribute.

    uv run python scripts/run_bayes_arm.py --arm local_level
    uv run python scripts/run_bayes_arm.py --arm local_level --no-donors

Writes results/bayes_<arm>[_nodonors].{csv,json}.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

warnings.filterwarnings("ignore")
# A pytensor graph-rewrite pass raises an int8 OverflowError it then swallows;
# it floods stderr without affecting sampling.
logging.getLogger("pytensor.graph.rewriting.basic").setLevel(logging.CRITICAL)

from scpanel.panels import load_panel  # noqa: E402
from scpanel.paths import RESULTS, ensure_dirs  # noqa: E402
from scpanel.placebo import PlaceboConfig, run_placebos  # noqa: E402

SEED = 20260904


def build(arm: str, use_donors: bool, args):
    kw = dict(
        alpha=args.alpha, draws=args.draws, tune=args.tune,
        chains=args.chains, random_seed=args.seed, use_donors=use_donors,
    )
    if arm == "reduced":
        from scpanel.estimators import BayesReducedFormSC

        return BayesReducedFormSC(
            target_accept=args.target_accept, ar_order=args.ar_order, **kw
        )
    if arm == "local_level":
        from scpanel.estimators import BayesLocalLevelSC

        return BayesLocalLevelSC(
            target_accept=args.target_accept,
            level_prior_scale=args.level_prior_scale, **kw,
        )
    from scpanel.estimators import BayesARSC

    return BayesARSC(**kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="local_level", choices=["local_level", "ar1", "reduced"])
    ap.add_argument("--panels", nargs="+", default=["favorita", "m5", "eia930"])
    ap.add_argument("--no-donors", action="store_true")
    ap.add_argument("--n-pre", type=int, default=180)
    ap.add_argument("--n-post", type=int, default=28)
    ap.add_argument("--n-donors", type=int, default=30)
    ap.add_argument("--n-treated", type=int, default=1)
    ap.add_argument("--n-reps", type=int, default=100)
    ap.add_argument("--tau", type=float, default=0.0,
                    help="injected multiplicative lift; 0.0 is the null arm")
    ap.add_argument("--effect-shape", default="step", choices=["step", "ramp"])
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--tune", type=int, default=500)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--target-accept", type=float, default=0.9)
    ap.add_argument("--ar-order", type=int, default=5,
                    help="reduced arm: AR order on the differenced series")
    ap.add_argument(
        "--level-prior-scale", type=float, default=0.1,
        help="sigma_level ~ HalfNormal(this * sd(y_pre)); 0.1 centres alpha ~0.095",
    )
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--rep-start", type=int, default=0,
        help="fit only replicates [rep-start, rep-stop); the draws for every "
             "replicate are still made, so chunks concatenate to the full run",
    )
    ap.add_argument("--rep-stop", type=int, default=None)
    ap.add_argument(
        "--tag", default="",
        help="suffix for the output stem, so cells can run as parallel jobs",
    )
    args = ap.parse_args()

    ensure_dirs()
    use_donors = not args.no_donors
    rows, frames = [], []
    for name in args.panels:
        panel = load_panel(name)
        cfg = PlaceboConfig(
            n_pre=args.n_pre, n_post=args.n_post, n_donors=args.n_donors,
            n_treated=args.n_treated,
            n_reps=args.n_reps, alpha=args.alpha, rank_inference=False,
            tau=args.tau, effect_shape=args.effect_shape,
        )
        t0 = time.time()
        stop = args.n_reps if args.rep_stop is None else args.rep_stop
        reps = None if (args.rep_start, stop) == (0, args.n_reps) else range(args.rep_start, stop)
        res = run_placebos(
            panel, cfg, seed=args.seed, estimator=build(args.arm, use_donors, args),
            progress_every=max(args.n_reps // 4, 1), reps=reps,
        )
        frames.append(res.assign(panel_name=name))
        row = {
            "panel": name,
            "arm": args.arm,
            "donors": use_donors,
            "tau": args.tau,
            "n_reps": len(res),
            # With tau=0 this is the false positive rate; with tau>0 it is power.
            "reject_rate": float(res["reject"].mean()),
            "fpr": float(res["reject"].mean()),
            "coverage_of_true": float(res["covers_true"].mean()),
            "mean_att_true": float(res["att_true"].mean()),
            "mean_att_error": float(res["att_error"].mean()),
            "mean_se": float(res["se"].mean()),
            "mean_ci_width": float((res["ci_high"] - res["ci_low"]).mean()),
            "p90_abs_effect_pct": float(np.percentile(res["effect_pct"].abs(), 90)),
            "median_abs_effect_pct": float(np.percentile(res["effect_pct"].abs(), 50)),
            "runtime_sec": round(time.time() - t0),
        }
        # Sampler health, so a calibrated-looking rate cannot be an artefact.
        if "smoothing_alpha" in res:
            row["mean_smoothing_alpha"] = float(res["smoothing_alpha"].mean())
        if "mcmc_divergences" in res:
            row["mean_divergences"] = float(res["mcmc_divergences"].mean())
            if res["mcmc_att_rhat"].notna().any():
                row["pct_att_rhat_ok"] = float((res["mcmc_att_rhat"] < 1.01).mean())
                row["median_att_ess"] = float(res["mcmc_att_ess"].median())
        rows.append(row)
        print(json.dumps(row), flush=True)

    stem = f"bayes_{args.arm}" + ("" if use_donors else "_nodonors")
    if args.tau:
        stem = f"{stem}_tau{args.tau:g}"
    if args.tag:
        stem = f"{stem}_{args.tag}"
    pd.concat(frames, ignore_index=True).to_csv(RESULTS / f"{stem}.csv", index=False)
    (RESULTS / f"{stem}.json").write_text(
        json.dumps({"seed": args.seed, "config": vars(args), "summary": rows}, indent=2)
    )
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    print(f"\nwrote results/{stem}.{{csv,json}}")


if __name__ == "__main__":
    main()
