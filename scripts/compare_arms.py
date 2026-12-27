"""Compare inference procedures on identical placebo replicates.

The null arm is run twice per panel with the same seed and config -- once with
simplex-NNLS, once with the CausalPy Bayesian fitter -- so `run_placebos` draws
the same windows, treated units and donor pools both times. That makes this a
paired comparison of the *inference procedure* with the estimator held fixed.

    uv run python scripts/run_null_arm.py --panel favorita
    uv run python scripts/run_null_arm.py --panel favorita --estimator causalpy
    uv run python scripts/compare_arms.py

Writes results/arm_comparison.{csv,json}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scpanel.paths import RESULTS, ensure_dirs

PANELS = ("favorita", "m5", "eia930")

# Every procedure reported, and the rejection column it decides on. The NNLS and
# CausalPy arms contribute different subsets, so missing columns are skipped.
PROCEDURES = [
    ("pre-period SE (standard)", "nnls", "reject", "se"),
    ("block SE", "nnls", "reject_block", "se_block"),
    ("permutation", "nnls", "reject_rank", None),
    ("CausalPy mu (default)", "causalpy", "reject", "se"),
    ("CausalPy ppc", "causalpy", "reject_ppc", "se_ppc"),
]


def _paired(panel: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The two arms for one panel, truncated to their common replicates."""
    nnls = pd.read_csv(RESULTS / f"null_{panel}.csv")
    cp_path = RESULTS / f"null_{panel}_causalpy.csv"
    if not cp_path.exists():
        return nnls, None
    cp = pd.read_csv(cp_path)
    n = min(len(nnls), len(cp))
    nnls, cp = nnls.iloc[:n].copy(), cp.iloc[:n].copy()
    # The pairing is the whole point of the comparison, so verify it rather
    # than trusting that the two runs used the same seed.
    for col in ("start_date", "treated_units", "n_donors_used"):
        if not (nnls[col].values == cp[col].values).all():
            raise ValueError(
                f"{panel}: arms are not paired on {col!r}; rerun both with the same seed"
            )
    return nnls, cp


def _rows(panel: str, nnls: pd.DataFrame, cp: pd.DataFrame | None) -> list[dict]:
    # The denominator for every understatement figure: the actual sampling SD of
    # the ATT across replicates. Under the null this is what a correct SE targets.
    sd_null = float(nnls["att"].std(ddof=1))
    out = []
    for label, arm, rej_col, se_col in PROCEDURES:
        df = nnls if arm == "nnls" else cp
        if df is None or rej_col not in df:
            continue
        row = {
            "panel": panel,
            "procedure": label,
            "n_reps": len(df),
            "fpr": float(df[rej_col].mean()),
            "true_null_sd": sd_null,
        }
        if se_col and se_col in df:
            mean_se = float(df[se_col].mean())
            row["mean_se"] = mean_se
            row["se_understatement"] = sd_null / mean_se if mean_se > 0 else np.nan
        out.append(row)
    return out


def _nesting(nnls: pd.DataFrame, cp: pd.DataFrame) -> dict:
    """Do the two arms disagree symmetrically, or is one strictly more permissive?"""
    a, b = nnls["reject"].astype(bool), cp["reject"].astype(bool)
    return {
        "both": int((a & b).sum()),
        "neither": int((~a & ~b).sum()),
        "causalpy_only": int((~a & b).sum()),
        "nnls_only": int((a & ~b).sum()),
    }


def main() -> None:
    ensure_dirs()
    rows, nesting = [], {}
    for panel in PANELS:
        if not (RESULTS / f"null_{panel}.csv").exists():
            print(f"  (skipping {panel}: no null arm on disk)")
            continue
        nnls, cp = _paired(panel)
        rows += _rows(panel, nnls, cp)
        if cp is not None:
            nesting[panel] = _nesting(nnls, cp)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "arm_comparison.csv", index=False)
    (RESULTS / "arm_comparison.json").write_text(
        json.dumps({"comparison": rows, "nesting": nesting}, indent=2)
    )

    show = df.copy()
    show["fpr"] = (100 * show["fpr"]).round(1)
    for col in ("mean_se", "se_understatement"):
        show[col] = show[col].round(4) if col == "mean_se" else show[col].round(2)
    print("\nFalse positive rate at nominal 5%, paired replicates\n")
    print(show.to_string(index=False))

    if nesting:
        print("\nRejection overlap, NNLS vs CausalPy mu (same replicates)\n")
        for panel, n in nesting.items():
            print(
                f"  {panel:9s} both {n['both']:4d}  neither {n['neither']:4d}  "
                f"CausalPy-only {n['causalpy_only']:4d}  NNLS-only {n['nnls_only']:4d}"
            )
    print("\nwrote results/arm_comparison.{csv,json}")


if __name__ == "__main__":
    main()
