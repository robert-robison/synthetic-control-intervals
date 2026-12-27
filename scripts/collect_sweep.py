"""Summarize the design sweep: FPR and detectable lift per (cell, method).

Reads every arm's results for every sweep cell, including chunk files that have
not been merged yet, so it can be run while the sweep is still going. The
baseline cell (daily, 28 days, 30 donors, 1 treated) comes from the published
files. Writes results/sweep_summary.csv.

    uv run python scripts/collect_sweep.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_calibration import overlap_hac, apply_design_effect  # noqa: E402
from sweep_jobs import PANELS, fast_cells, slow_cells  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
TAG = re.compile(r"(?P<panel>[a-z0-9]+)-(?P<gran>[DW])(?P<post>\d+)-d(?P<donors>\w+)-t(?P<treated>\d+)$")


def _load(stem: str) -> pd.DataFrame | None:
    """<stem>.csv if merged, else the concatenation of its chunk files."""
    full = RESULTS / f"{stem}.csv"
    if full.exists():
        return pd.read_csv(full)
    parts = sorted(RESULTS.glob(f"{stem}.part*-*.csv"))
    if not parts:
        return None
    return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).sort_values("rep")


def _arms(name: str) -> list[tuple[str, str, object, object]]:
    """(method, stem, reject, width) for every arm, `name` being a cell tag or a
    baseline panel name. reject/width are column names or callables."""
    lo_hi = lambda lo, hi: (lambda d: d[hi] - d[lo])
    return [
        ("iid residual SE", f"null_{name}", "reject", lo_hi("ci_low", "ci_high")),
        ("Block SE", f"null_{name}", "reject_block", None),
        ("Abadie permutation", f"null_{name}", "reject_rank", "ci_width_rank"),
        # Multi-treated cells only: placebo groups of the treated group's size.
        ("Abadie permutation (group)", f"grouprank_{name}", "reject_rank_group",
         "ci_width_rank_group"),
        ("CausalImpact (default)", f"r_causalimpact_{name}_pls001", "reject", lo_hi("lo", "hi")),
        ("CausalImpact (sd=0.1)", f"r_causalimpact_{name}_pls01", "reject", lo_hi("lo", "hi")),
        ("Matched Markets (TBR)", f"matched_markets_{name}", "reject", "width"),
        ("CWZ t-test (K=3)", f"ttest_k3_{name}", "reject", lo_hi("lo", "hi")),
        ("scpi (gaussian)", f"scpi_{name}", "reject_gaussian", "width_gaussian"),
        ("GeoLift (default)", f"geolift_{name}", lambda d: d["pvalue"] < 0.05, "width"),
        ("GeoLift (block)", f"geolift_{name}_block", lambda d: d["pvalue"] < 0.05, "width"),
        ("CausalPy (mu)", f"null_{name}_causalpy", "reject", lo_hi("ci_low", "ci_high")),
        ("Local level +donors", f"bayes_local_level_{name}", "reject", lo_hi("ci_low", "ci_high")),
    ]


def _get(d, spec):
    if spec is None:
        return pd.Series(np.nan, index=d.index)
    return spec(d) if callable(spec) else d[spec]


def summarize(name: str, meta: dict) -> list[dict]:
    base = _load(f"null_{name}")
    if base is None:
        return []
    start = pd.to_datetime(base["start_date"])
    start_days = pd.Series((start - start.min()).dt.days.to_numpy(), index=base["rep"].to_numpy())
    # Calendar length of a window: weekly cells and Rossmann's six-day weeks
    # make it differ from the row count, so measure it from the dates.
    pre_days = (pd.to_datetime(base["treatment_date"]) - start).dt.days.median()
    n_pre, n_post = int(base["cfg_n_pre"].iloc[0]), int(base["cfg_n_post"].iloc[0])
    window_days = float(pre_days) * (n_pre + n_post) / n_pre
    rows = []
    for method, stem, rej, wid in _arms(name):
        d = _load(stem)
        if d is None or not len(d):
            continue
        r = pd.Series(np.asarray(_get(d, rej), float), index=d["rep"].to_numpy())
        w = pd.Series(np.asarray(_get(d, wid), float), index=d["rep"].to_numpy())
        ok, wok = r.notna(), np.isfinite(w)
        med = float(w[wok].median()) if wok.any() else np.nan
        var_binom, var_hac = overlap_hac(r, start_days.reindex(r.index), window_days)
        rows.append({**meta, "method": method, "n": int(ok.sum()),
                     "fpr": float(r[ok].mean()), "var_binom": var_binom, "var_hac": var_hac,
                     "mde_median_pct": float(np.exp(med / 2) - 1) if np.isfinite(med) else np.nan})
    return rows


def main() -> None:
    rows = []
    for p in PANELS:
        rows += summarize(p, {"panel": p, "gran": "D", "post": 28, "donors": "30",
                              "treated": 1, "cell": f"{p}-D28-d30-t1"})
        for c in {c["tag"]: c for c in fast_cells(p) + slow_cells(p)}.values():
            m = TAG.match(c["tag"]).groupdict()
            rows += summarize(c["tag"], {"panel": p, "gran": m["gran"], "post": int(m["post"]),
                                         "donors": m["donors"], "treated": int(m["treated"]),
                                         "cell": c["tag"]})
    out = apply_design_effect(pd.DataFrame(rows), "cell")
    out.to_csv(RESULTS / "sweep_summary.csv", index=False)
    done = out.groupby("method")["cell"].nunique()
    print(f"{len(out)} (cell, method) results; cells with results per method:")
    print(done.to_string())


if __name__ == "__main__":
    main()
