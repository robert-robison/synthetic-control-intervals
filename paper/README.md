# Paper: calibration audit of synthetic control software

`main.tex` is a working draft for review. Every table, figure and number in it is
generated from `results/`; nothing is transcribed by hand.

```bash
uv run python paper/make_assets.py        # tables -> paper/generated/, figures -> paper/figures/,
                                          # in-text numbers -> paper/generated/numbers.tex
cd paper && tectonic -X compile main.tex  # -> main.pdf
```

Numbers quoted in the prose are LaTeX macros (`\defaultsLo`, `\ciPointOneHi`, ...)
defined in `generated/numbers.tex`, so re-running `make_assets.py` after any change
to `results/` updates the text as well as the tables. Red `[...]` marks are open
items (`\todo{}`).

Inputs, all in `results/`:

- `calibration_summary.csv` -- the five-panel baseline, from `scripts/collect_calibration.py`
- `sweep_summary.csv` -- the design sweep, from `scripts/collect_sweep.py`
  (includes the group-matched permutation, `grouprank_*.csv`)
- per-replicate interval files for each method (power and detectable lift), and
  `null_*.csv` window dates (the overlap design effect)
- `gap_structure_*.json` (`scripts/run_gap_structure.py`) and
  `gap_model_comparison.json` (`scripts/run_gap_model_test_fitted.py`) -- mechanism
- `insample_vs_oos.csv` (`scripts/run_insample_vs_oos.py`) -- the overfitting check
- `fit_absorbs.csv` (`scripts/run_fit_absorbs.py`) -- how much weight fitting
  removes slow variation from the residuals
- `mechanism.csv` (`scripts/run_mechanism.py`) -- synthetic panels
- `cwz_drift_sim.csv` (`scripts/sim_cwz_drift.py`) -- CWZ t-test under drift
- `causalimpact_level_prior_check.csv` (`scripts/r/check_level_prior.R`) -- how much
  CausalImpact's level prior decides the fitted drift
