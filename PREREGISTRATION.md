# Pre-registration: held-out panels and matched replicate counts

Written 2026-09-29, **before** any new panel was loaded or any new arm was run.
Nothing below may be edited after results exist. Deviations go in a dated
"Deviations" section at the bottom, with the reason.

## Why

The headline "one documented argument restores calibration" was found on the
three panels it was developed on (Favorita, M5, EIA-930). The local-level prior
scale (0.1) and CausalImpact's `prior.level.sd = 0.1` were not chosen blind to
those panels. The new panels are the out-of-sample test of those settings.

## New panels

Construction rules are fixed here, before the FPR of anything is seen.

**CTA L station entries** (City of Chicago data portal, dataset `5neh-572f`,
daily entries per station). Units are stations; outcome is daily rides.
- Span 2010-01-01 to 2019-12-31. 2020 onward is excluded: the COVID collapse is
  a system-wide break outside the scope of a geo experiment.
- Zero or missing days count as missing. Keep stations with >=99% coverage over
  the span and a mean of >=500 entries/day. Interpolate gaps of <=3 days.
- Christmas Day is dropped panel-wide, as for the retail panels.

**Rossmann store sales** (Kaggle `rossmann-store-sales`, `train.csv`), if the
competition rules can be accepted. Units are stores; outcome is daily sales.
- Sundays are dropped panel-wide (almost all stores are closed); so is any date
  on which more than half of the stores are closed.
- Zero sales count as missing. Keep stores with >=98% coverage on the remaining
  dates and mean daily sales >= 1,000. Interpolate gaps of <=3 days.
- Geometry is kept in rows (180 pre, 28 post), as for every other panel, so the
  post-period is ~4.7 calendar weeks here.

## Fixed design (all panels, old and new)

Unchanged from the published harness: seed `20260904`; one treated unit; 30
random donors (all eligible if fewer); 180-day pre-period, 28-day post-period;
log scale (Matched Markets on levels, converted); nominal alpha = 5%, two-sided.
**500 replicates for every method on every panel.**

## Methods and their settings

Package defaults, with only alpha moved to 0.05:
CausalPy 0.9.0 (`mu` interval), Matched Markets TBR, CausalImpact 1.4.1
(`prior.level.sd = 0.01`), GeoLift 2.7.5 (`conformal_type = "iid"`).

The alternatives under test, fixed now:
- CausalImpact `prior.level.sd = 0.1` (the package documentation's "when in
  doubt" value).
- GeoLift `conformal_type = "block"`.
- Local level + donors in PyMC, `level_prior_scale = 0.1`, forecast interval.
- Abadie unit permutation (RMSPE ratio rank).

New principled comparators, settings fixed now:
- **CWZ t-test** (Chernozhukov, Wüthrich & Zhu, arXiv 1812.10820), the authors'
  `scinference` R code (`sc.cf`), SC weights, **K = 3** (the paper's
  recommended robust default), t with K-1 df.
- **scpi** (Cattaneo, Feng, Palomba & Titiunik), Python `scpi_pkg` 4.0.0:
  simplex weights, prediction interval for the **post-period average** effect,
  in-sample and out-of-sample levels each 0.025 so the combined interval
  targets 95%. Other options at package defaults. Exact call recorded in
  `scripts/run_scpi.py` before its first full run.

## Pre-registered predictions

1. **Defaults over-reject** on every new panel: FPR > 5% for all four package
   defaults, with the iid residual SE in the 40-70% range seen so far.
2. **Documented alternatives are calibrated** on the new panels: CausalImpact
   0.1, GeoLift block and the local-level model each reject at a rate whose
   overlap-robust 95% interval (below) contains 5% or lies below it.
3. **The fingerprint predicts the naive FPR out of sample.** From the 14-panel
   sweep (`results/panel_sweep.csv`):

       FPR_iid = 0.405 + 0.463 * gap_ar1      (R^2 = 0.788, residual sd 0.042)

   where `gap_ar1` is the mean pre-period gap lag-1 autocorrelation over the
   panel's replicates. Prediction interval: +/- 0.084 (2 residual sd). Checked
   against the observed iid FPR on each new panel.

No prediction is made for scpi or the t-test.

## Uncertainty on each FPR

Replicates overlap in calendar time, so the binomial SE is too small.
Replicates are sorted by window start date and clustered into consecutive
208-day calendar blocks; the SE of the rejection rate is cluster-robust over
those blocks. "Calibrated" means that interval contains 5% or lies below it.

## Exploratory (not pre-registered)

Post-period length sweep (7/14/28/56 days) on the fast arms; anything else added
later is labelled exploratory in the write-up.

## Deviations

- 2026-09-29, CTA, before any placebo was run on it: the export has two
  slightly different counts for the same station and day on 41 days in
  Jul-Aug 2011 (618 station-days, e.g. 2,021 vs 2,017). They are averaged. The
  rules above did not anticipate duplicates; summing would have doubled those
  days.
- 2026-09-29, after the pre-registered K = 3 t-test was seen on Favorita, M5
  and EIA-930 (FPR 5.4 / 9.0 / 4.8%, median widths very large): a K = 6 run is
  added as **exploratory**, because the paper justifies larger K when the
  pre-period is moderate or long. K = 3 stays the pre-registered result.
- 2026-11-02, after all results were in: the uncertainty on each FPR is no longer
  the cluster-robust SE over 208-day start-date blocks. Panels yield only 4-17
  such clusters (Rossmann 4), too few for that estimator to be reliable; some
  cluster SEs came out implausibly below the binomial SE. Replaced by the
  binomial SE inflated by a design effect: a Bartlett-kernel HAC variance over
  calendar time (pair weight = window overlap fraction) divided by the binomial
  variance, pooled as the median over methods per panel, floored at 1. The paper
  reports the held-out scoring under both. The one verdict that changes: GeoLift
  block on CTA fails under the pre-registered SE and is calibrated under the
  revised one. The pre-registration's "calibrated" (interval contains 5% or lies
  below) corresponds to "calibrated or conservative" in the paper.
