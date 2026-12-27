# Synthetic Control Intervals Are Too Narrow: Auditing Open-Source Packages Using Real Data

Code, results and paper source for a calibration audit of four open-source
synthetic control packages: CausalPy, Google's Matched Markets, CausalImpact and
GeoLift. The paper is in [`paper/`](paper/); every table, figure and number in it
is generated from [`results/`](results/).

## The study

We run thousands of placebo experiments on five real datasets. Each one takes a
random 208-day window (180-day pre-period, 28-day post-period), a random treated
unit and 30 random donors, and applies no treatment. The true effect is zero, so
every significant result is a false positive, and a calibrated 95% interval
should reject about 5% of the time. Every method sees the same 500 windows per
dataset.

| Dataset | Unit | Outcome | Units | Span |
|---|---|---|---|---|
| Corporación Favorita | store | sales | 40 | 2013–2017 |
| M5 (Walmart) | store × department | units | 70 | 2011–2016 |
| EIA-930 | balancing authority | electricity demand | 32 | 2016–2019 |
| CTA | rail station | entries | 118 | 2010–2019 |
| Rossmann | store | sales | 862 | 2013–2015 |

CTA and Rossmann were added after the study was developed on the first three, as
a held-out test with pre-registered predictions
([`PREREGISTRATION.md`](PREREGISTRATION.md), scored in
[`HELD_OUT_RESULTS.md`](HELD_OUT_RESULTS.md)).

## Findings

False positive rate at a nominal 5%, range across the five datasets:

| Procedure | FPR |
|---|---|
| CausalPy 0.9.0, default | 69.0–80.4% |
| Matched Markets 1.0.0 (TBR), default | 29.2–68.0% |
| CausalImpact 1.4.1, default (`prior.level.sd = 0.01`) | 10.4–35.0% |
| GeoLift 2.7.5, default (`conformal_type = "iid"`) | 9.4–22.2% |
| Simplex SC, iid / HAC / block residual SE | 17.2–69.8% |
| CausalImpact, `prior.level.sd = 0.1` | 0.6–5.6% |
| GeoLift, `conformal_type = "block"` | 6.4–7.4% |
| Local level + donors (ours, PyMC) | 2.4–5.8% |
| Abadie unit permutation | 2.2–4.0% |
| `scpi` 4.0.0, post-period average | 0.4–2.2% |
| CWZ t-test, K = 3 | 4.8–9.0% |

- **All four package defaults over-reject** on every dataset. So do standard
  errors built from in-sample residuals, including HAC and block corrections.
- **The cause is drift.** The gap between a treated unit and its synthetic
  control wanders persistently instead of fluctuating around a fixed level, so
  post-period errors share a sign and don't cancel when averaged. The default
  intervals either treat daily errors as independent or leave out observation
  noise entirely.
- **Calibration costs precision.** The procedures that control false positives
  need lifts of roughly 9–28% to detect an effect with 50% power. Three of the
  four package defaults claim 2–8%. `scpi` and the CWZ t-test, the most
  principled methods in the literature, are no more precise.
- **The results hold across designs:** test length (14, 28 or 56 days), donor
  pool size and number of treated geographies. Longer tests make the
  independence-based intervals worse. On weekly data, the fixed drift prior that
  works on daily data (CausalImpact 0.1, our local level) over-rejects.

**Practical advice:** don't trust default intervals; prefer the conservative
options (CausalImpact `prior.level.sd = 0.1`, GeoLift `conformal_type =
"block"`); and run placebo backtests that match your planned design, both to
check calibration and to find the lift you can actually detect. Power at any lift
can be read from the null backtest without simulating effects, because for
methods fitted on the pre-period an injected lift shifts the interval without
changing its width (`scripts/run_power.py`).

## Repository layout

| Path | Contents |
|---|---|
| `paper/` | `main.tex`, `refs.bib`, `make_assets.py` (builds every table, figure and in-text number), `generated/`, `figures/` |
| `src/scpanel/` | Placebo harness (`placebo.py`), dataset loaders (`panels/`), estimators (`estimators/`: simplex NNLS, CausalPy adapter, local level) |
| `scripts/` | Data downloads, one runner per method, the design sweep, the mechanism analyses |
| `scripts/r/` | CausalImpact, GeoLift and CWZ t-test runners |
| `results/` | Per-replicate results and summaries (committed; large exported window CSVs are not) |
| `tests/` | `uv run pytest -m "not slow"` |

## Reproduce

Everything uses the seed `20260904`. Data is downloaded to `data/`, never
committed. The results are already in `results/`, so to rebuild the paper alone
skip to [Build the paper](#build-the-paper).

### Setup

```bash
uv sync --all-extras        # Python 3.11+; extras: dev, analysis, causalpy, scpi, matched-markets, kaggle
sudo apt-get install -y g++ # without a C compiler, PyTensor (CausalPy, local level) is ~20x slower
```

R 4.5 with packages in `~/R/library`: CausalImpact 1.4.1 (bsts 0.9.11),
GeoLift 2.7.5 (`remotes::install_github("facebookincubator/GeoLift-Legacy@db34ea4")`;
the repo was renamed from GeoLift in December 2026) and limSolve. The CWZ
t-test sources the authors' code:

```bash
git clone https://github.com/kwuthrich/scinference data/vendor/scinference
git -C data/vendor/scinference checkout 567c6889ce0a1d269a62d415b88aa6baf723a3fe
```

### Data

```bash
uv run python scripts/download_m5.py         # Zenodo, CC BY 4.0
uv run python scripts/download_eia930.py     # Zenodo (PUDL), public domain
uv run python scripts/download_cta.py        # City of Chicago data portal
uv run python scripts/download_favorita.py   # Kaggle; credentials and accepted rules needed (see docstring)
uv run python scripts/download_rossmann.py   # Kaggle, same
```

### Baseline: every method on one dataset

Shown for `favorita`; repeat for `m5`, `eia930`, `cta` and `rossmann`. The R,
Matched Markets, `scpi` and t-test arms read windows exported by
`export_windows.py`, which reproduces the harness's random draws exactly, so
every method sees the same replicates.

```bash
P=favorita
uv run python scripts/run_null_arm.py --panel $P                        # simplex SC: iid/HAC/block SE, Abadie permutation
uv run python scripts/run_null_arm.py --panel $P --estimator causalpy   # CausalPy (hours per dataset)
uv run python scripts/run_bayes_arm.py --arm local_level --panels $P --n-reps 500 --draws 400 --tune 400 --tag $P
uv run python scripts/run_bayes_arm.py --arm local_level --panels $P --n-reps 500 --draws 400 --tune 400 --tag $P --no-donors

uv run python scripts/export_windows.py --panel $P --n-reps 500
uv run python scripts/export_windows.py --panel $P --n-reps 500 --scale level   # TBR sums geos, so it runs on levels
uv run python scripts/run_matched_markets.py --panel $P --n-reps 500
uv run python scripts/run_scpi.py --panel $P --n-reps 500
Rscript scripts/r/run_causalimpact.R $P 500 0.01
Rscript scripts/r/run_causalimpact.R $P 500 0.1
Rscript scripts/r/run_geolift.R $P 500 iid TRUE
Rscript scripts/r/run_geolift.R $P 500 block TRUE _block
Rscript scripts/r/run_ttest.R $P 500 3

uv run python scripts/collect_calibration.py   # -> results/calibration_summary.csv
```

The slow arms (CausalPy, local level, GeoLift, CausalImpact) take
`--rep-start/--rep-stop` (Python) or `REP_FROM/REP_TO` (R) to split a run into
parts; `scripts/merge_parts.py` stitches them back together and refuses gaps or
overlaps. Memory, not cores, limits how many MCMC runs fit at once.

### Design sweep

```bash
uv run python scripts/sweep_jobs.py              # writes logs/sweep_exports.sh and job queues
bash logs/sweep_exports.sh
scripts/runqueue.sh logs/sweep_light.txt logs/sweep_light_N   # N = max concurrent jobs, editable while running
scripts/runqueue.sh logs/sweep_heavy.txt logs/sweep_heavy_N
uv run python scripts/collect_sweep.py           # -> results/sweep_summary.csv
```

A cell's tag reads `<dataset>-<D|W><post-period>-d<donors>-t<treated>`, for
example `cta-D56-dall-t3`. The group-matched permutation is run separately on
each multi-treated cell (tags ending `-t3` or `-t10`), with flags matching the
tag; "all" donors is `--n-donors 10000` (200 for Rossmann):

```bash
uv run python scripts/run_group_permutation.py --panel cta --n-post 56 --n-donors 10000 \
    --n-treated 3 --tag cta-D56-dall-t3
```

### Mechanism and appendix analyses

```bash
uv run python scripts/run_gap_structure.py --panel $P --n-reps 200   # variance ratios of out-of-sample gap means
uv run python scripts/run_gap_model_test_fitted.py                   # local level fit to the gap (Appendix C)
uv run python scripts/run_insample_vs_oos.py                         # overfitting check
uv run python scripts/run_fit_absorbs.py                             # how much weight fitting removes drift
uv run python scripts/run_mechanism.py                               # synthetic panels (Appendix D)
uv run python scripts/sim_cwz_drift.py                               # CWZ t-test under simulated drift
Rscript scripts/r/check_level_prior.R                                # how much CausalImpact's prior decides the drift
```

### Build the paper

```bash
uv run python paper/make_assets.py   # tables -> paper/generated/, figures -> paper/figures/, numbers -> generated/numbers.tex
cd paper && tectonic main.tex        # -> main.pdf
```

See [`paper/README.md`](paper/README.md) for which result file feeds which part
of the paper.

## Superseded files

Kept so the history is legible; nothing in the paper reads them.

- `scripts/run_gap_model_test.py` fixed the local level's signal-to-noise ratio
  instead of estimating it and reached the wrong conclusion;
  `run_gap_model_test_fitted.py` replaces it.
- `scripts/r/run_conformal.R` and `run_conformal_ci.R` drove augsynth directly
  with settings that turned out not to be GeoLift's defaults; `run_geolift.R`
  calls GeoLift itself. Their `results/r_conformal_*.csv` are unused.
- `scripts/run_panel_sweep.py` (the 14-panel fingerprint regression behind the
  pre-registered prediction), `run_robustness.py`, `compare_arms.py`,
  `run_duration_example.py` and the `plot_*.py` scripts come from earlier phases
  of the project.

## Related work

[Recast's simulation study](https://research.getrecast.com/geolift-sim-study)
benchmarks the same four packages on simulated panels whose only
geography-specific persistence is stationary AR(1) noise. This study uses real
data, runs each package with its defaults on identical windows, and identifies
drift as the cause of the miscalibration.
