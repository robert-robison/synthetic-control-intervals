# Held-out results, scored against PREREGISTRATION.md

Scored 2026-10-01, from `results/calibration_summary.csv` (built by
`scripts/collect_calibration.py`). Every method has 500 replicates on every
panel. Intervals are +/- 2 cluster-robust SE, clustered by 208-day calendar
block of window start, as pre-registered.

*Note added 2026-12-27: the commit hashes cited below (0d190e2, 16e9dea) are from
the original development repository. This public repository starts from a single
snapshot of it, so those commits do not appear in its history.*

**Timestamp caveat.** PREREGISTRATION.md was committed (0d190e2, 2026-09-30
17:24 EDT) before any Rossmann result existed, so Rossmann is a true
pre-registered test. For CTA the file was written before the panel was loaded,
but the commit came after its null arm ran: for CTA it is a record, not a
timestamped pre-registration.

## Prediction 1: package defaults over-reject

| default | CTA | Rossmann |
|---|---|---|
| CausalPy (`mu`) | 70.8 +/- 2.5% | 69.2 +/- 4.4% |
| Matched Markets (TBR) | 52.8 +/- 5.0% | 29.2 +/- 11.3% |
| CausalImpact (0.01) | 10.4 +/- 2.8% | 16.0 +/- 3.7% |
| GeoLift (`iid`) | 13.8 +/- 2.5% | 10.6 +/- 5.1% |
| iid residual SE | 52.2 +/- 4.0% | 39.6 +/- 7.9% |

**Held** for all four package defaults on both panels: every interval lies
above 5%. The iid residual SE was predicted to land in 40-70%; Rossmann's
39.6% is 0.4 points under that range, well inside its own interval.

## Prediction 2: the documented alternatives are calibrated

| method | CTA | Rossmann |
|---|---|---|
| CausalImpact `prior.level.sd = 0.1` | 0.8 +/- 0.8% (pass) | 0.6 +/- 0.6% (pass) |
| GeoLift `conformal_type = "block"` | 7.2 +/- 2.1% (**fail**) | 6.8 +/- 3.0% (pass) |
| Local level + donors, prior 0.1 | 5.8 +/- 2.4% (pass) | 3.2 +/- 1.4% (pass) |

**Mostly held.** CausalImpact at 0.1 and the local-level model are calibrated
on both held-out panels (CausalImpact conservatively). GeoLift's block option
fails on CTA by the pre-registered criterion. Across all five panels it reads
6.4 / 7.0 / 7.4 / 7.2 / 6.8%: near nominal but consistently ~2 points liberal,
with the interval excluding 5% on EIA-930 and CTA.

## Prediction 3: the fingerprint predicts the naive FPR

`FPR_iid = 0.405 + 0.463 * gap_ar1`, band +/- 0.084.

| panel | gap_ar1 | predicted | band | observed | |
|---|---|---|---|---|---|
| CTA | 0.322 | 55.4% | 47.0-63.8% | 52.2% | hit |
| Rossmann | 0.187 | 49.2% | 40.8-57.6% | 39.6% | **miss** |

**One hit, one miss.** The Rossmann miss is 1.2 points below the band. The
fingerprint orders panels correctly but its point predictions do not transfer
reliably; the write-up should say so rather than quote R^2 = 0.79.

## Not pre-registered: the principled comparators

No prediction was made for scpi or the CWZ t-test. FPR across the five panels
(Favorita, M5, EIA-930, CTA, Rossmann):

- scpi (gaussian, the pre-registered primary): 0.4 / 0.8 / 2.2 / 2.0 / 0.8% --
  valid but conservative, with median detectable lifts of 12-37%.
- CWZ t-test, K = 3 (pre-registered): 5.4 / 9.0 / 4.8 / 5.0 / 6.0% -- near
  nominal except M5, and very wide on EIA-930 (median detectable lift 50%).
- CWZ t-test, K = 6 (exploratory): 6.6 / 10.4 / 6.0 / 5.0 / 8.2%.

## Related change outside the pre-registration

The local-level arm on the three development panels was re-run on corrected
code. The published 5.0 / 3.0 / 2.6% came from a version that reused one
forecast-innovation matrix for every replicate (fixed in 16e9dea but never
re-run). With the fix: 4.6 / 3.4 / 2.4%. The conclusion is unchanged.

## Addendum, 2026-11-02: standard errors revised

The intervals above use the pre-registered cluster-robust SE. Panels yield only
4-17 clusters, too few for it, so the paper switches to a binomial SE inflated by a
calendar-overlap design effect (see the Deviations log in PREREGISTRATION.md). Under
the revised SE, GeoLift block on CTA is calibrated rather than failing; pooled over
all five panels it is 7.0% +/- 1.1, still about two points above nominal. No other
held-out verdict changes. The paper also distinguishes "calibrated" (interval
contains 5%) from "conservative" (entirely below), which the pre-registration did
not.
