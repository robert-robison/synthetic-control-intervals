"""Do the headline false positive rates depend on two arbitrary design choices?

The null arm fixes the donor pool at 30 and fits on the log scale. Neither is
forced by the data:

  donors -- 30 is not standard practice. Classic SCM and geo-experiment tooling
            use every available untreated unit. 30 is held fixed here so the
            three panels differ on their statistical properties rather than on
            pool size (39, 69 and 31 units are available), because donor count
            relative to pre-period length is itself one of the channels
            `run_mechanism.py` isolates.
  scale  -- levels are the more common choice in this literature. Logs are used
            because the estimand is multiplicative and unit sizes differ by
            1-2 orders of magnitude, but on logs the synthetic control is a
            weighted geometric rather than arithmetic mean, so it is a
            genuinely different estimand.

This sweeps both axes so the headline is not resting on either.

    uv run python scripts/run_robustness.py

Writes results/robustness.{csv,json}.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scpanel.panels import load_panel
from scpanel.paths import RESULTS, ensure_dirs
from scpanel.placebo import PlaceboConfig, run_placebos

SEED = 20260904
N_REPS = 500
PANELS = ("favorita", "m5", "eia930")

# A donor count larger than any pool, so the harness falls back to "everything
# available" via min(n_donors, pool.size).
ALL_DONORS = 10_000


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    rows = []
    for name in PANELS:
        panel = load_panel(name)
        available = panel.n_units - 1  # pool after the treated unit is removed
        print(f"{name}: {panel.n_units} units, {available} donors available", flush=True)
        for donor_label, n_donors in (("30 (published)", 30), ("all", ALL_DONORS)):
            for scale in ("log", "level"):
                cfg = PlaceboConfig(
                    n_pre=180, n_post=28, n_donors=n_donors, scale=scale,
                    n_reps=N_REPS, rank_inference=False,
                )
                res = run_placebos(panel, cfg, seed=SEED)
                rows.append({
                    "panel": name,
                    "donor_setting": donor_label,
                    # With the "all" setting the pool varies by window, because
                    # eligibility is screened per replicate; report the spread.
                    "donors_used_mean": float(res["n_donors_used"].mean()),
                    "donors_used_min": int(res["n_donors_used"].min()),
                    "donors_used_max": int(res["n_donors_used"].max()),
                    "donors_available": available,
                    "scale": scale,
                    "fpr": float(res["reject"].mean()),
                    "fpr_block": float(res["reject_block"].mean()),
                    "mean_active_donors": float(res["n_active_donors"].mean()),
                    "mean_fit_ratio": float(res["fit_ratio"].mean()),
                })
                print(f"  {donor_label:14s} {scale:5s} -> FPR {rows[-1]['fpr']:.1%}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "robustness.csv", index=False)
    (RESULTS / "robustness.json").write_text(
        json.dumps({"seed": SEED, "n_reps": N_REPS, "sweep": rows}, indent=2)
    )

    print("\nFalse positive rate by donor pool and scale (nominal 5%)\n")
    print(
        df.pivot_table(
            index=["panel", "donor_setting", "donors_used_mean"],
            columns="scale", values="fpr",
        ).to_string(float_format=lambda v: f"{100 * v:.1f}%")
    )
    print("\nDonors receiving non-zero weight (why pool size barely matters)\n")
    print(
        df[df["scale"] == "log"]
        .pivot_table(index="panel", columns="donor_setting", values="mean_active_donors")
        .round(1).to_string()
    )
    print(f"\nwrote results/robustness.{{csv,json}}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
