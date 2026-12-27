"""Build every table, figure and in-text number in the paper from results/.

Nothing in paper/main.tex is transcribed by hand: tables are \\input from
paper/generated/, figures are read from paper/figures/, and numbers quoted in
the prose are LaTeX macros defined in paper/generated/numbers.tex. Re-run this
after any change to results/ and the paper follows.

    uv run python paper/make_assets.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
GEN = ROOT / "paper" / "generated"
FIG = ROOT / "paper" / "figures"
sys.path.insert(0, str(ROOT / "scripts"))
from collect_calibration import WINDOW, _cluster_se  # noqa: E402

PANELS = ["favorita", "m5", "eia930", "cta", "rossmann"]
PANEL_NAME = {"favorita": "Favorita", "m5": "M5", "eia930": "EIA-930", "cta": "CTA",
              "rossmann": "Rossmann"}

# (key in calibration_summary, display name, group)
METHODS = [
    ("CausalPy (mu)", "CausalPy", "Package defaults"),
    ("Matched Markets (TBR)", "Matched Markets (TBR)", "Package defaults"),
    ("CausalImpact (default)", "CausalImpact", "Package defaults"),
    ("GeoLift (default)", "GeoLift", "Package defaults"),
    ("iid residual SE", "Residual SE, iid", "Residual-based corrections"),
    ("HAC (Newey-West)", "Residual SE, HAC", "Residual-based corrections"),
    ("Block SE", "Residual SE, block", "Residual-based corrections"),
    ("CausalImpact (sd=0.1)", r"CausalImpact, \texttt{prior.level.sd = 0.1}", "Documented alternatives"),
    ("GeoLift (block)", r'GeoLift, \texttt{conformal\_type = "block"}', "Documented alternatives"),
    ("Local level +donors", "Local level + donors", "Other procedures"),
    ("Local level, no donors", "Local level, no donors", "Other procedures"),
    ("Abadie permutation", "Abadie unit permutation", "Other procedures"),
    ("scpi (gaussian)", "scpi (Gaussian bounds)", "Principled alternatives"),
    ("CWZ t-test (K=3)", "CWZ $t$-test ($K=3$)", "Principled alternatives"),
]
GROUP_ORDER = ["Package defaults", "Residual-based corrections", "Documented alternatives",
               "Other procedures", "Principled alternatives"]

# Per-replicate intervals on the log scale, for power at any lift. Every method
# here is fitted on the pre-period only, so an injected lift shifts its interval
# rigidly; GeoLift's conformal test also uses post-period residuals, so for it
# the shift is an approximation (flagged in the table note).
INTERVALS = {
    "CausalPy (mu)": ("null_{p}_causalpy.csv", "ci_low", "ci_high"),
    "Matched Markets (TBR)": ("matched_markets_{p}.csv", "lo", "hi"),
    "CausalImpact (default)": ("r_causalimpact_{p}_pls001.csv", "lo", "hi"),
    "GeoLift (default)": ("geolift_{p}.csv", "lower", "upper"),
    "CausalImpact (sd=0.1)": ("r_causalimpact_{p}_pls01.csv", "lo", "hi"),
    "GeoLift (block)": ("geolift_{p}_block.csv", "lower", "upper"),
    "Local level +donors": ("bayes_local_level_{p}.csv", "ci_low", "ci_high"),
    "Local level, no donors": ("bayes_local_level_nodonors_{p}.csv", "ci_low", "ci_high"),
    "Abadie permutation": ("null_{p}.csv", "ci_low_rank", "ci_high_rank"),
    "scpi (gaussian)": ("scpi_{p}.csv", "lo_gaussian", "hi_gaussian"),
    "CWZ t-test (K=3)": ("ttest_k3_{p}.csv", "lo", "hi"),
}
GRID = np.round(np.arange(0.0, 1.0001, 0.0025), 4)
# Procedures whose 80%-power lift is not reported: they reject a large share of
# true nulls, so their empirical power is high at any lift, including zero.
OVER_REJECT = {"CausalPy (mu)", "Matched Markets (TBR)", "CausalImpact (default)", "GeoLift (default)"}

# Reference palette (dataviz skill, light mode), fixed order, never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED, GRIDC = "#1f1f1e", "#6b6a64", "#e4e3de"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def macro(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def mde80(lo, hi):
    """Smallest lift at which the interval excludes zero in >= 80% of replicates."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ok = np.isfinite(lo) & np.isfinite(hi)
    lo, hi = lo[ok], hi[ok]
    for tau in GRID:
        s = np.log1p(tau)
        if np.mean((lo + s > 0) | (hi + s < 0)) >= 0.8:
            return tau
    return np.nan


# ---------------------------------------------------------------- tables ---
def tab_panels(out: list[str]) -> None:
    screens = {
        "favorita": ("store", "sales", r"mean $\ge$ 100 units/day, $\ge$98\% coverage"),
        "m5": ("store $\\times$ dept", "units", r"mean $\ge$ 5 units/day"),
        "eia930": ("balancing authority", "MW demand", r"mean $\ge$ 500\,MW, $\ge$99.5\% coverage"),
        "cta": ("rail station", "entries", r"mean $\ge$ 500/day, $\ge$99\% coverage; 2010--19"),
        "rossmann": ("store", "sales", r"mean $\ge$ 1{,}000/day, $\ge$98\% coverage; Mon--Sat"),
    }
    rows = []
    for p in PANELS:
        j = json.load(open(RES / f"null_{p}.json"))["panel"]
        unit, outcome, screen = screens[p]
        rows.append(f"{PANEL_NAME[p]} & {unit} & {outcome} & {j['n_units']} & "
                    f"{j['n_periods']:,}".replace(",", "{,}") + f" & {j['start'][:4]}--{j['end'][:4]} & {screen} \\\\")
    (GEN / "tab_panels.tex").write_text(
        "\\begin{tabular}{lllrrll}\n\\toprule\n"
        "Data Source & Unit & Outcome & Units & Days & Span & Screens \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_fpr(cal: pd.DataFrame, out: list[str]) -> None:
    lines = ["\\begin{tabular}{l" + "c" * len(PANELS) + "}", "\\toprule",
             "Procedure & " + " & ".join(PANEL_NAME[p] for p in PANELS) + " \\\\", "\\midrule"]
    for g in GROUP_ORDER:
        lines.append(f"\\multicolumn{{{len(PANELS) + 1}}}{{l}}{{\\emph{{{g}}}}} \\\\")
        for key, name, grp in METHODS:
            if grp != g:
                continue
            cells = []
            for p in PANELS:
                r = cal[(cal.panel == p) & (cal.method == key)]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                cell = f"{pct(r.fpr)} {{\\scriptsize $\\pm${pct(2 * r.fpr_se)}}}"
                if r.verdict == "over-rejecting":
                    cell = f"\\textbf{{{cell}}}"
                elif r.verdict == "conservative":
                    cell = f"\\textit{{{cell}}}"
                cells.append(cell)
            lines.append(f"\\quad {name} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (GEN / "tab_fpr.tex").write_text("\n".join(lines) + "\n")


def tab_mde(cal: pd.DataFrame, out: list[str]) -> dict:
    keys = [k for k, _, g in METHODS if k in INTERVALS]
    names = {k: n for k, n, _ in METHODS}
    m80 = {}
    lines = ["\\begin{tabular}{l" + "c" * len(PANELS) + "}", "\\toprule",
             "Procedure & " + " & ".join(PANEL_NAME[p] for p in PANELS) + " \\\\", "\\midrule"]
    for k in keys:
        cells = []
        for p in PANELS:
            f, lo, hi = INTERVALS[k]
            path = RES / f.format(p=p)
            r = cal[(cal.panel == p) & (cal.method == k)]
            if not path.exists() or r.empty:
                cells.append("--")
                continue
            d = pd.read_csv(path)
            med = r.iloc[0].mde_median_pct
            if k in OVER_REJECT:
                # Rejects true nulls so often that "80% power" is reached at or
                # near zero lift; the empirical figure would be meaningless.
                cells.append(f"{pct(med)} / --")
                continue
            m = mde80(d[lo], d[hi])
            m80[(k, p)] = m
            cells.append(f"{pct(med)} / {pct(m) if np.isfinite(m) else '$>$100'}")
        dagger = "$^\\dagger$" if k.startswith("GeoLift") else ""
        lines.append(f"{names[k]}{dagger} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_mde.tex").write_text("\n".join(lines) + "\n")
    return m80


def tab_mechanism(cal: pd.DataFrame, out: list[str]) -> None:
    ks = ["k1", "k2", "k4", "k7", "k14", "k28"]
    lines = ["\\begin{tabular}{lcccccc@{\\hskip 1.5em}ccc}", "\\toprule",
             " & \\multicolumn{6}{c}{Variance ratio of out-of-sample gap means, block of $k$ days}"
             " & \\multicolumn{3}{c}{FPR of residual-based SE} \\\\",
             "\\cmidrule(lr){2-7}\\cmidrule(lr){8-10}",
             "Dataset & 1 & 2 & 4 & 7 & 14 & 28 & iid & HAC & block \\\\", "\\midrule"]
    vr28 = []
    for p in PANELS:
        g = json.load(open(RES / f"gap_structure_{p}.json"))["variance_ratio"]
        vr28.append(g["k28"])
        f = [cal[(cal.panel == p) & (cal.method == m)].iloc[0].fpr
             for m in ("iid residual SE", "HAC (Newey-West)", "Block SE")]
        lines.append(f"{PANEL_NAME[p]} & " + " & ".join(f"{g[k]:.2f}" for k in ks) + " & "
                     + " & ".join(f"{pct(x)}\\%" for x in f) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_mechanism.tex").write_text("\n".join(lines) + "\n")
    out += [macro("vrTwentyEightLo", f"{min(vr28):.1f}"), macro("vrTwentyEightHi", f"{max(vr28):.1f}")]


def tab_sweep(sw: pd.DataFrame, out: list[str]) -> None:
    sw = sw.copy()
    sw["setting"] = sw.gran + sw.post.astype(str) + "-d" + sw.donors.astype(str) + "-t" + sw.treated.astype(str)
    cols = [("D14-d30-t1", "14\\,d"), ("D28-d30-t1", "28\\,d"), ("D56-d30-t1", "56\\,d"),
            ("W2-d30-t1", "2\\,wk"), ("W4-d30-t1", "4\\,wk"), ("W8-d30-t1", "8\\,wk"),
            ("D28-dall-t1", "all"), ("D28-d30-t3", "3"), ("D28-d30-t10", "10")]
    meths = [("iid residual SE", "Residual SE, iid"), ("Matched Markets (TBR)", "Matched Markets"),
             ("CausalPy (mu)", "CausalPy"), ("CausalImpact (default)", "CausalImpact"),
             ("GeoLift (default)", "GeoLift"),
             ("CausalImpact (sd=0.1)", "CausalImpact, 0.1"), ("GeoLift (block)", "GeoLift, block"),
             ("Local level +donors", "Local level + donors"),
             ("Abadie permutation", "Abadie permutation$^\\ddagger$"),
             ("CWZ t-test (K=3)", "CWZ $t$-test"), ("scpi (gaussian)", "scpi")]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             " & \\multicolumn{3}{c}{Daily, post-period} & \\multicolumn{3}{c}{Weekly, post-period}"
             " & Donors & \\multicolumn{2}{c}{Treated geos} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-8}\\cmidrule(lr){9-10}",
             "Procedure & " + " & ".join(c for _, c in cols) + " \\\\", "\\midrule"]
    for key, name in meths:
        cells = []
        for s, _ in cols:
            k = "Abadie permutation (group)" if key == "Abadie permutation" and s.endswith(("t3", "t10")) else key
            r = sw[(sw.setting == s) & (sw.method == k)]
            cells.append("--" if r.empty else f"{pct(r.fpr.mean())}")
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_sweep.tex").write_text("\n".join(lines) + "\n")

    fac = sw[(sw.gran == "D") & sw.post.isin([28, 56]) & sw.donors.isin(["30", "all"]) & sw.treated.isin([1, 3])]
    fmeths = [("iid residual SE", "Residual SE, iid"), ("Matched Markets (TBR)", "Matched Markets"),
              ("CausalPy (mu)", "CausalPy"), ("CausalImpact (default)", "CausalImpact"),
              ("GeoLift (default)", "GeoLift"), ("CausalImpact (sd=0.1)", "CausalImpact, 0.1"),
              ("GeoLift (block)", "GeoLift, block"), ("Local level +donors", "Local level + donors")]
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Procedure & Mean FPR & 28$\\to$56 days & 30$\\to$all donors & 1$\\to$3 treated \\\\", "\\midrule"]
    effects = {}
    for key, name in fmeths:
        s = fac[fac.method == key]
        e = lambda c, a, b: 100 * (s[s[c] == b].fpr.mean() - s[s[c] == a].fpr.mean())
        eff = (e("post", 28, 56), e("donors", "30", "all"), e("treated", 1, 3))
        effects[key] = eff
        lines.append(f"{name} & {pct(s.fpr.mean())} & " + " & ".join(f"{v:+.1f}" for v in eff) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_factorial.tex").write_text("\n".join(lines) + "\n")

    get = lambda s, k: sw[(sw.setting == s) & (sw.method == k)].fpr.mean()
    out += [
        macro("naiveFourteen", pct(get("D14-d30-t1", "iid residual SE"), 0)),
        macro("naiveTwentyEight", pct(get("D28-d30-t1", "iid residual SE"), 0)),
        macro("naiveFiftySix", pct(get("D56-d30-t1", "iid residual SE"), 0)),
        macro("naiveWeekTwo", pct(get("W2-d30-t1", "iid residual SE"), 0)),
        macro("naiveWeekEight", pct(get("W8-d30-t1", "iid residual SE"), 0)),
        macro("ciPointOneWeekly", pct(get("W4-d30-t1", "CausalImpact (sd=0.1)"))),
        macro("llWeekly", pct(get("W4-d30-t1", "Local level +donors"))),
        macro("blockWeekly", pct(get("W4-d30-t1", "GeoLift (block)"))),
        macro("mmFourteen", pct(get("D14-d30-t1", "Matched Markets (TBR)"), 0)),
        macro("mmTwentyEight", pct(get("D28-d30-t1", "Matched Markets (TBR)"), 0)),
        macro("mmFiftySix", pct(get("D56-d30-t1", "Matched Markets (TBR)"), 0)),
        macro("ciPointOneDaily", pct(get("D28-d30-t1", "CausalImpact (sd=0.1)"))),
        macro("llDaily", pct(get("D28-d30-t1", "Local level +donors"))),
        macro("horizonNaiveEffect", f"{effects['iid residual SE'][0]:.0f}"),
        macro("horizonMMEffect", f"{effects['Matched Markets (TBR)'][0]:.0f}"),
    ]
    for key, nm in [("CausalImpact (sd=0.1)", "ciPointOne"), ("Local level +donors", "llDonors"),
                    ("GeoLift (block)", "geoBlock")]:
        wk = sw[(sw.setting == "W4-d30-t1") & (sw.method == key)].set_index("panel")
        over = [PANEL_NAME[p] for p in PANELS if p in wk.index and wk.loc[p, "verdict"] == "over-rejecting"]
        out += [macro(f"{nm}WeeklyOverPanels", _join(over)),
                macro(f"{nm}WeeklyMax", pct(wk.fpr.max()))]
    gp = sw[sw.method == "Abadie permutation (group)"].fpr
    sp = sw[(sw.method == "Abadie permutation") & (sw.treated > 1)].fpr
    out += [macro("groupPermLo", pct(gp.groupby(sw.setting).mean().min())),
            macro("groupPermHi", pct(gp.groupby(sw.setting).mean().max())),
            macro("singlePermLo", pct(sp.groupby(sw.setting).mean().min())),
            macro("singlePermHi", pct(sp.groupby(sw.setting).mean().max()))]

    rows = []
    for s in ["D28-d30-t3", "D56-d30-t3", "D28-dall-t3", "D56-dall-t3", "D28-d30-t10"]:
        a = sw[(sw.setting == s) & (sw.method == "Abadie permutation")]
        b = sw[(sw.setting == s) & (sw.method == "Abadie permutation (group)")]
        lab = s.replace("D", "").replace("-d30", ", 30 donors").replace("-dall", ", all donors").replace("-t", ", ") + " treated"
        lab = lab.replace("28,", "28 days,").replace("56,", "56 days,")
        rows.append(f"{lab} & {pct(a.fpr.mean())} & {pct(b.fpr.mean())} & "
                    f"{pct(a.mde_median_pct.mean())} & {pct(b.mde_median_pct.mean())} \\\\")
    (GEN / "tab_groupperm.tex").write_text(
        "\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{FPR (\\%)} & "
        "\\multicolumn{2}{c}{Detectable lift (\\%)} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
        "Setting & single-unit & group & single-unit & group \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def headline_numbers(cal: pd.DataFrame, m80: dict, out: list[str]) -> None:
    dflt = cal[cal.method.isin(["CausalPy (mu)", "Matched Markets (TBR)", "CausalImpact (default)",
                                "GeoLift (default)"])]
    out += [macro("defaultsLo", pct(dflt.fpr.min())), macro("defaultsHi", pct(dflt.fpr.max()))]
    for key, nm in [("CausalPy (mu)", "causalpy"), ("Matched Markets (TBR)", "mm"),
                    ("CausalImpact (default)", "ciDefault"), ("GeoLift (default)", "geoDefault"),
                    ("CausalImpact (sd=0.1)", "ciPointOne"), ("GeoLift (block)", "geoBlock"),
                    ("Local level +donors", "llDonors"), ("Abadie permutation", "abadie"),
                    ("scpi (gaussian)", "scpi"), ("CWZ t-test (K=3)", "cwz"),
                    ("iid residual SE", "naive"), ("HAC (Newey-West)", "hac"), ("Block SE", "block")]:
        s = cal[cal.method == key].fpr
        out += [macro(f"{nm}Lo", pct(s.min())), macro(f"{nm}Hi", pct(s.max()))]
    for key, nm in [("CausalPy (mu)", "causalpy"), ("Matched Markets (TBR)", "mm"),
                    ("CausalImpact (default)", "ciDefault"), ("CausalImpact (sd=0.1)", "ciPointOne"),
                    ("GeoLift (block)", "geoBlock"), ("Local level +donors", "llDonors"),
                    ("Abadie permutation", "abadie"), ("scpi (gaussian)", "scpi")]:
        s = cal[cal.method == key].mde_median_pct
        out += [macro(f"{nm}MdeLo", pct(s.min())), macro(f"{nm}MdeHi", pct(s.max()))]
    calib = cal[cal.method.isin(["CausalImpact (sd=0.1)", "GeoLift (block)", "Local level +donors",
                                 "Abadie permutation"])].mde_median_pct
    claim = cal[cal.method.isin(["CausalPy (mu)", "Matched Markets (TBR)", "CausalImpact (default)"])].mde_median_pct
    out += [macro("calibMdeLo", pct(calib.min(), 0)), macro("calibMdeHi", pct(calib.max(), 0)),
            macro("claimMdeLo", pct(claim.min(), 0)), macro("claimMdeHi", pct(claim.max(), 0))]
    # Detectable lift of each documented alternative relative to its package's
    # default, per dataset. Reported separately: GeoLift's default is far less
    # overconfident, so its fix costs much less.
    mde = lambda p, k: cal[(cal.panel == p) & (cal.method == k)].mde_median_pct.iloc[0]
    ci = [mde(p, "CausalImpact (sd=0.1)") / mde(p, "CausalImpact (default)") for p in PANELS]
    geo = [mde(p, "GeoLift (block)") / mde(p, "GeoLift (default)") for p in PANELS]
    out += [macro("ciCostLo", f"{min(ci):.1f}"), macro("ciCostHi", f"{max(ci):.1f}"),
            macro("geoCostLo", f"{min(geo):.1f}"), macro("geoCostHi", f"{max(geo):.1f}")]


def _join(names: list[str]) -> str:
    if not names:
        return "none"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def verdict_macros(cal: pd.DataFrame, out: list[str]) -> None:
    """Which panels each method is conservative / over-rejecting on, as text."""
    for key, nm in [("CausalImpact (sd=0.1)", "ciPointOne"), ("GeoLift (block)", "geoBlock"),
                    ("Local level +donors", "llDonors"), ("Abadie permutation", "abadie"),
                    ("scpi (gaussian)", "scpi"), ("CWZ t-test (K=3)", "cwz")]:
        sub = cal[cal.method == key].set_index("panel")
        for v, tag in [("conservative", "Conservative"), ("over-rejecting", "Over")]:
            names = [PANEL_NAME[p] for p in PANELS if p in sub.index and sub.loc[p, "verdict"] == v]
            out += [macro(f"{nm}{tag}Panels", _join(names)), macro(f"{nm}{tag}Count", str(len(names)))]
        pooled = sub.fpr.mul(sub.n).sum() / sub.n.sum()
        se = np.sqrt(pooled * (1 - pooled) / sub.n.sum() * sub.design_effect.mean())
        out += [macro(f"{nm}Pooled", pct(pooled)), macro(f"{nm}PooledTwoSE", pct(2 * se))]
    de = cal.groupby("panel").design_effect.first()
    ratio = (cal.var_hac / cal.var_binom).where(cal.var_binom > 0)
    out += [macro("designEffectLo", f"{de.min():.2f}"), macro("designEffectHi", f"{de.max():.2f}"),
            macro("hacBinomRatio", f"{ratio.median():.2f}")]
    rows = []
    for p in ("cta", "rossmann"):
        for key, name in [("CausalImpact (sd=0.1)", "CausalImpact, 0.1"), ("GeoLift (block)", "GeoLift, block"),
                          ("Local level +donors", "Local level + donors")]:
            r = cal[(cal.panel == p) & (cal.method == key)].iloc[0]
            # Both columns use the paper's three-way verdict (same rule as
            # collect_calibration.py); only the standard error differs. The
            # pre-registered "pass" is calibrated or conservative.
            score = lambda se: ("over-rejecting" if r.fpr - 2 * se > 0.05
                                else "conservative" if r.fpr + 2 * se < 0.05 else "calibrated")
            rows.append(f"{PANEL_NAME[p]} & {name} & {pct(r.fpr)} & "
                        f"$\\pm${pct(2 * r.fpr_se_cluster)} ({score(r.fpr_se_cluster)}) & "
                        f"$\\pm${pct(2 * r.fpr_se)} ({score(r.fpr_se)}) \\\\")
    # Number of 208-day start-date clusters per dataset, as collect_calibration.py
    # forms them for the pre-registered cluster-robust SE.
    nclus = []
    for p in PANELS:
        st = pd.to_datetime(pd.read_csv(RES / f"null_{p}.csv", usecols=["start_date"]).start_date)
        nclus.append(((st - st.min()).dt.days // WINDOW).nunique())
    out += [macro("clustersLo", str(min(nclus))), macro("clustersHi", str(max(nclus)))]
    (GEN / "tab_prereg_criteria.tex").write_text(
        "\\begin{tabular}{llccc}\n\\toprule\n"
        "Dataset & Procedure & FPR (\\%) & pre-registered cluster SE & design-effect SE \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_prereg(cal: pd.DataFrame, out: list[str]) -> None:
    """The pre-registered predictions on the two held-out panels, scored."""
    rows = []
    for p in ("cta", "rossmann"):
        nd = pd.read_csv(RES / f"null_{p}.csv")
        ar1 = nd.gap_ar1.mean()
        pred = 0.405 + 0.463 * ar1
        obs = nd.reject.mean()
        rows.append(f"{PANEL_NAME[p]} & {ar1:.3f} & {pct(pred)} & {pct(pred - 0.084)}--{pct(pred + 0.084)} & "
                    f"{pct(obs)} & {'hit' if abs(obs - pred) <= 0.084 else 'miss'} \\\\")
    (GEN / "tab_prereg_fingerprint.tex").write_text(
        "\\begin{tabular}{lccccc}\n\\toprule\n"
        "Dataset & mean gap AR(1) & predicted FPR & band & observed & \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_synthetic(out: list[str]) -> None:
    """Synthetic-panel channel isolation (scripts/run_mechanism.py)."""
    m = pd.read_csv(RES / "mechanism.csv")
    sr = m[m.channel == "serial"]
    rows = [f"{r.idio_ar1:.2f} & {r.gap_ar1:.2f} & {pct(r.fpr)} & {pct(r.fpr_block)} \\\\"
            for r in sr.itertuples()]
    (GEN / "tab_synthetic.tex").write_text(
        "\\begin{tabular}{cccc}\n\\toprule\n"
        "Idiosyncratic AR(1) & gap AR(1) & FPR, iid SE & FPR, block SE \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # Correlation of adjacent 14-day block means of a unit-variance AR(1) with the
    # largest coefficient tested: why the block SE stops short at high persistence.
    phi, n = float(sr.idio_ar1.max()), 14
    idx = np.arange(2 * n)
    cov = phi ** np.abs(idx[:, None] - idx[None, :])
    w1, w2 = np.r_[np.ones(n), np.zeros(n)] / n, np.r_[np.zeros(n), np.ones(n)] / n
    out += [macro("synthMaxAr", f"{phi:.2f}"),
            macro("synthBlockCorr", f"{(w1 @ cov @ w2) / (w1 @ cov @ w1):.1f}")]
    out += [macro("synthSerialHi", pct(sr.fpr.max())),
            macro("synthSerialBlockHi", pct(sr.fpr_block.max()))]


def side_results(out: list[str]) -> None:
    sim = pd.read_csv(RES / "cwz_drift_sim.csv")
    out += [macro("cwzSimNoise", pct(sim[sim.drift_share == 0].fpr.iloc[0])),
            macro("cwzSimDriftHi", pct(sim[sim.drift_share > 0.4].fpr.max()))]
    # In-sample residual spread vs out-of-sample error (run_insample_vs_oos.py).
    oos = pd.read_csv(RES / "insample_vs_oos.csv")
    for name, col in [("DayOne", "rms_day1"), ("Size", "size_28d"),
                      ("Mean", "mean_vs_naive_se"), ("Avg", "non_averaging")]:
        out += [macro(f"oos{name}Lo", f"{oos[col].min():.1f}"),
                macro(f"oos{name}Hi", f"{oos[col].max():.1f}")]
    # Same days, weights fitted in vs out of sample (run_fit_absorbs.py).
    fa = pd.read_csv(RES / "fit_absorbs.csv")
    cut_d, cut_m = 1 - fa.daily_var_in_over_out, 1 - fa.mean28_var_in_over_out
    out += [macro("absorbDailyLo", f"{100 * cut_d.min():.0f}"),
            macro("absorbDailyHi", f"{100 * cut_d.max():.0f}"),
            macro("absorbMeanLo", f"{100 * cut_m.min():.0f}"),
            macro("absorbMeanHi", f"{100 * cut_m.max():.0f}")]
    pc = pd.read_csv(RES / "causalimpact_level_prior_check.csv")
    out += [macro("priorCheckWeightHeavyLo", f"{pc.w32_guess01.min():.3f}"),
            macro("priorCheckWeightHeavyHi", f"{pc.w32_guess01.max():.3f}")]
    gm = json.load(open(RES / "gap_model_comparison.json"))["panels"]
    z = [v["pct_windows_q_at_zero"] for v in gm.values()]
    out += [macro("qZeroLo", pct(min(z), 0)), macro("qZeroHi", pct(max(z), 0))]
    rows = []
    for p in PANELS:
        if p in gm:
            v = gm[p]
            rows.append(f"{PANEL_NAME[p]} & {v['vr_observed'][-1]:.2f} & {v['vr_local_level_fitted'][-1]:.2f} & "
                        f"{v['err_local_level_fitted']:.2f} & {pct(v['pct_windows_q_at_zero'], 0)}\\% \\\\")
    (GEN / "tab_gapmodel.tex").write_text(
        "\\begin{tabular}{lcccc}\n\\toprule\n"
        "Dataset & VR(28), observed & VR(28), fitted local level & mean $|\\log|$ error, $k=1..28$ & "
        "windows with $\\hat q = 0$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


# --------------------------------------------------------------- figures ---
def _spread(ys, gap):
    """Label positions for line ends: keep order, push apart to at least `gap`."""
    order = np.argsort(ys)
    pos = np.array(ys, float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    out = np.empty_like(pos)
    out[order] = pos
    return out


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    return plt


def fig_fpr_mde(cal: pd.DataFrame) -> None:
    plt = _style()
    from matplotlib.lines import Line2D
    pkgs = [("CausalPy", "CausalPy (mu)", None), ("Matched Markets", "Matched Markets (TBR)", None),
            ("CausalImpact", "CausalImpact (default)", "CausalImpact (sd=0.1)"),
            ("GeoLift", "GeoLift (default)", "GeoLift (block)")]
    shapes = {"favorita": "o", "m5": "s", "eia930": "^", "cta": "D", "rossmann": "v"}
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    ax.axhspan(2.5, 7.5, color="#eeede8", lw=0, zorder=0)
    ax.axhline(5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    for i, (lab, dflt, alt) in enumerate(pkgs):
        for p in PANELS:
            for key, filled in [(dflt, True), (alt, False)]:
                if key is None:
                    continue
                r = cal[(cal.panel == p) & (cal.method == key)].iloc[0]
                ax.scatter(100 * r.mde_median_pct, 100 * r.fpr, s=34, marker=shapes[p],
                           facecolor=SERIES[i] if filled else "white", edgecolor=SERIES[i],
                           linewidth=1.4, zorder=3)
    ax.set_xlabel("Detectable lift at 50% power (median interval half-width, % of baseline)")
    ax.set_ylabel("False positive rate at nominal 5% (%)")
    ax.set_xlim(0, None); ax.set_ylim(-2, 85)
    ax.grid(axis="y", color=GRIDC, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    h1 = [Line2D([], [], marker="o", ls="", markerfacecolor=SERIES[i], markeredgecolor=SERIES[i], label=lab)
          for i, (lab, _, _) in enumerate(pkgs)]
    h2 = [Line2D([], [], marker=shapes[p], ls="", markerfacecolor="#9a998f", markeredgecolor="#9a998f",
                 label=PANEL_NAME[p]) for p in PANELS]
    h3 = [Line2D([], [], marker="o", ls="", markerfacecolor="#9a998f", markeredgecolor="#9a998f", label="default"),
          Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#9a998f",
                 markeredgewidth=1.4, label="documented alternative")]
    leg = ax.legend(handles=h1 + h2 + h3, frameon=False, fontsize=7.5, ncol=1, loc="upper right")
    ax.text(ax.get_xlim()[1] * 0.995, 11, "5% $\\pm$ 2.5 points: about two standard\nerrors at 500 placebos",
            ha="right", va="bottom", fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG / "fig_fpr_mde.pdf"); plt.close(fig)


def fig_horizon(sw: pd.DataFrame) -> None:
    plt = _style()
    meths = [("iid residual SE", "Residual SE, iid", "o"), ("Matched Markets (TBR)", "Matched Markets", "s"),
             ("CausalImpact (default)", "CausalImpact", "^"),
             ("CausalImpact (sd=0.1)", "CausalImpact, 0.1", "D"), ("Abadie permutation", "Abadie permutation", "v")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    for ax, gran, posts, xl in [(axes[0], "D", [14, 28, 56], "Post-period (days), daily data"),
                                (axes[1], "W", [2, 4, 8], "Post-period (weeks), weekly data")]:
        ax.axhline(5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ends = []
        for i, (key, lab, mk) in enumerate(meths):
            y = [100 * sw[(sw.gran == gran) & (sw.post == p) & (sw.donors == "30") & (sw.treated == 1)
                          & (sw.method == key)].fpr.mean() for p in posts]
            ax.plot(posts, y, color=SERIES[i], lw=2, marker=mk, ms=5)
            ends.append(y[-1])
        if gran == "W":
            for (key, lab, mk), yl in zip(meths, _spread(ends, 4.5)):
                ax.annotate(lab, (posts[-1] * 1.12, yl), fontsize=7.5, color=INK, va="center")
        ax.set_xticks(posts); ax.set_xlabel(xl)
        ax.grid(axis="y", color=GRIDC, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].set_xlim(1.5, 13)
    axes[0].set_ylabel("False positive rate (%)\nmean of five datasets")
    fig.tight_layout()
    fig.savefig(FIG / "fig_horizon.pdf"); plt.close(fig)


def fig_varratio() -> None:
    plt = _style()
    ks = [1, 2, 4, 7, 14, 28]
    mk = {"favorita": "o", "m5": "s", "eia930": "^", "cta": "D", "rossmann": "v"}
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(28, 1.05, "white noise", ha="right", va="bottom", fontsize=7, color=MUTED)
    ends = []
    for i, p in enumerate(PANELS):
        g = json.load(open(RES / f"gap_structure_{p}.json"))["variance_ratio"]
        y = [g[f"k{k}"] for k in ks]
        ax.plot(ks, y, color=SERIES[i], lw=2, marker=mk[p], ms=4.5)
        ends.append(y[-1])
    for p, yl in zip(PANELS, _spread(ends, 0.55)):
        ax.annotate(PANEL_NAME[p], (28 * 1.15, yl), fontsize=7.5, color=INK, va="center")
    ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlim(0.9, 60)
    ax.set_xlabel("Block length k (days)")
    ax.set_ylabel("Variance ratio of k-day gap means")
    ax.grid(axis="y", color=GRIDC, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_varratio.pdf"); plt.close(fig)


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    cal = pd.read_csv(RES / "calibration_summary.csv")
    sw = pd.read_csv(RES / "sweep_summary.csv")
    out = ["% Generated by paper/make_assets.py -- do not edit by hand."]
    tab_panels(out)
    tab_fpr(cal, out)
    m80 = tab_mde(cal, out)
    tab_mechanism(cal, out)
    tab_sweep(sw, out)
    headline_numbers(cal, m80, out)
    tab_prereg(cal, out)
    verdict_macros(cal, out)
    tab_synthetic(out)
    side_results(out)
    (GEN / "numbers.tex").write_text("\n".join(out) + "\n")
    fig_fpr_mde(cal)
    fig_horizon(sw)
    fig_varratio()
    print(f"wrote {len(list(GEN.glob('*.tex')))} tables/macros and {len(list(FIG.glob('*.pdf')))} figures")


if __name__ == "__main__":
    main()
