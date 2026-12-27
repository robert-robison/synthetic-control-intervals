"""Generate the job lists for the design sweep.

The baseline cell (daily, 28-day post-period, 30 donors, 1 treated unit) is the
published run. Around it:

  Fast methods, 500 replicates, one variable at a time plus the factorial cells:
    horizon   daily 14 / 56 days; weekly 2 / 4 / 8 weeks (26-week pre-period)
    donors    100 (where a panel has that many) / all (Rossmann capped at 200)
    treated   3 / 10 geos, combined by geometric mean into one series
    factorial 56 days x all donors x 3 treated, every combination

  Slow methods (GeoLift iid and block, CausalPy, local level + donors), 200
  replicates: the 7 factorial cells around the baseline, plus weekly 4 weeks.
  Each comparison in a 2x2x2 factorial rests on four cells per side, so 200
  replicates per cell is enough to read the direction of every main effect.

Cells share the harness seed, so a cell's first 200 replicates are the same
windows for the slow methods as for the fast ones.

    uv run python scripts/sweep_jobs.py   # writes logs/sweep_*.{sh,txt}
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
PY = ".venv/bin/python"
XDG = "/tmp/scpanel-xdg"  # per-job cache dirs: arviz races on a shared one

PANELS = ["favorita", "m5", "eia930", "cta", "rossmann"]
MAX_UNITS = {"favorita": 40, "m5": 70, "eia930": 32, "cta": 118, "rossmann": 862}
DONOR_CAP = {"rossmann": 200}  # DMA scale; 861 donors is beyond any real geo test
ALL = 10_000                   # "all donors": the harness takes min(n, pool)


def cell(panel, gran, post, donors, treated):
    pre = 180 if gran == "D" else 26
    return {
        "panel": panel, "gran": gran, "pre": pre, "post": post,
        "donors": donors, "treated": treated,
        "load": panel if gran == "D" else f"{panel}@W",
        "tag": f"{panel}-{gran}{post}-d{donors}-t{treated}",
        "n_donors": {"30": 30, "100": 100, "all": DONOR_CAP.get(panel, ALL)}[donors],
    }


def fast_cells(panel):
    cells = [cell(panel, "D", 14, "30", 1), cell(panel, "D", 56, "30", 1)]
    cells += [cell(panel, "W", w, "30", 1) for w in (2, 4, 8)]
    if MAX_UNITS[panel] - 1 > 100:
        cells.append(cell(panel, "D", 28, "100", 1))
    cells += [cell(panel, "D", 28, "all", 1),
              cell(panel, "D", 28, "30", 3), cell(panel, "D", 28, "30", 10)]
    cells += [cell(panel, "D", 56, "all", 1), cell(panel, "D", 56, "30", 3),
              cell(panel, "D", 28, "all", 3), cell(panel, "D", 56, "all", 3)]
    return cells


def slow_cells(panel):
    return [cell(panel, "D", h, d, t)
            for h in (28, 56) for d in ("30", "all") for t in (1, 3)
            if (h, d, t) != (28, "30", 1)] + [cell(panel, "W", 4, "30", 1)]


def geom(c):
    return f"--n-pre {c['pre']} --n-post {c['post']}"


def env(c, lo=None, hi=None):
    e = f"N_PRE={c['pre']} N_POST={c['post']}"
    return e if lo is None else f"{e} REP_FROM={lo} REP_TO={hi}"


def main() -> None:
    LOGS.mkdir(exist_ok=True)
    exports, light, heavy = [], [], []
    all_fast = [c for p in PANELS for c in fast_cells(p)]
    all_slow = [c for p in PANELS for c in slow_cells(p)]
    for c in {c["tag"]: c for c in all_fast + all_slow}.values():
        base = (f"{PY} scripts/export_windows.py --panel {c['load']} {geom(c)} "
                f"--n-donors {c['n_donors']} --n-treated {c['treated']} --n-reps 500 --tag {c['tag']}")
        exports += [base, base + " --scale level"]

    for c in all_fast:
        t, log = c["tag"], f"logs/sweep/{c['tag']}"
        light.append(f"XDG_CACHE_HOME={XDG}/{t}-null {PY} scripts/run_null_arm.py --panel {c['load']} "
                     f"{geom(c)} --n-donors {c['n_donors']} --n-treated {c['treated']} "
                     f"--n-reps 500 --tag {t} > {log}-null.log 2>&1")
        for s in ("0.01", "0.1"):
            for lo, hi in ((0, 250), (250, 500)):
                light.append(f"{env(c, lo, hi)} Rscript scripts/r/run_causalimpact.R {t} 500 {s} "
                             f"> {log}-ci{s}-{lo}.log 2>&1")
        light.append(f"{PY} scripts/run_matched_markets.py --panel {t} --n-reps 500 {geom(c)} "
                     f"> {log}-mm.log 2>&1")
        light.append(f"{env(c)} Rscript scripts/r/run_ttest.R {t} 500 3 > {log}-ttest.log 2>&1")
        for lo, hi in ((0, 250), (250, 500)):
            light.append(f"{PY} scripts/run_scpi.py --panel {t} --n-reps 500 {geom(c)} "
                         f"--rep-start {lo} --rep-stop {hi} > {log}-scpi-{lo}.log 2>&1")

    for c in all_slow:
        t, log = c["tag"], f"logs/sweep/{c['tag']}"
        for lo, hi in ((0, 100), (100, 200)):
            for ctype, suffix in (("iid", ""), ("block", "_block")):
                light.append(f"{env(c, lo, hi)} Rscript scripts/r/run_geolift.R {t} 500 {ctype} TRUE "
                             f"{suffix} > {log}-geolift{suffix}-{lo}.log 2>&1")
            heavy.append(f"XDG_CACHE_HOME={XDG}/{t}-cp{lo} {PY} scripts/run_null_arm.py --panel {c['load']} "
                         f"--estimator causalpy {geom(c)} --n-donors {c['n_donors']} "
                         f"--n-treated {c['treated']} --n-reps 500 --rep-start {lo} --rep-stop {hi} "
                         f"--tag {t} > {log}-causalpy-{lo}.log 2>&1")
            heavy.append(f"XDG_CACHE_HOME={XDG}/{t}-ll{lo} {PY} scripts/run_bayes_arm.py --arm local_level "
                         f"--panels {c['load']} {geom(c)} --n-donors {c['n_donors']} "
                         f"--n-treated {c['treated']} --n-reps 500 --rep-start {lo} --rep-stop {hi} "
                         f"--draws 400 --tune 400 --tag {t}.part{lo}-{hi} > {log}-ll-{lo}.log 2>&1")

    (LOGS / "sweep_exports.sh").write_text("set -e\n" + "\n".join(exports) + "\n")
    (LOGS / "sweep_light.txt").write_text("\n".join(light) + "\n")
    (LOGS / "sweep_heavy.txt").write_text("\n".join(heavy) + "\n")
    print(f"{len(exports)} exports, {len(light)} light jobs, {len(heavy)} heavy jobs")
    print(f"fast cells {len(all_fast)}, slow cells {len(all_slow)}")


if __name__ == "__main__":
    main()
