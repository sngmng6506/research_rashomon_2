# R20 pilot — label-free judges (2026-12-17, exploratory)

Setup: NAM, tanh, h=16, n=2000 per split (protocol/r19_evo.json settings); benchmarks linear, nonlinear, control, triple; seeds 100-102; generic random walk, budget 400 passes, eps 0.08. Search conclusions under the N(0,1) prior; final conclusions, losses and flips on the test split (`val`). L0 = training loss. Raw table: results/labelfree_pilot.csv (work folder).

| judge | needs labels | passed | test precision | conclusions flipped on test | test score | max test loss change |
|---|---|---|---|---|---|---|
| labeled (search split) | yes | 184.1 | 0.974 | 1.08 | 0.106 | 9.7% |
| certified sup-bound | no | 17.3 | 1.000 | 0.17 | 0.024 | 0.2% |
| prior, Minkowski bound | no | 64.1 | 1.000 | 0.33 | 0.037 | 0.5% |
| prior, stationary f0 | no | 184.2 | 0.985 | 1.25 | 0.109 | 9.7% |

Flipped on test by benchmark (mean of 3): linear 2.00 / 0.67 / 0.67 / 2.00; nonlinear 1.00 / 0.00 / 0.33 / 1.67; triple 1.33 / 0.00 / 0.33 / 1.33; control 0 for all.

Reading:
- Worst-case bounds (sup or Minkowski) are sound (precision 1.0) but use 2-6% of the eps budget, so they find almost no counterexamples.
- The stationary-f0 prior judge (rms_{N(0,I)}|f - f0| <= sqrt(eps L0)) matches the labeled judge without any labels: same pass count, precision 0.985 vs 0.974, as many test flips. Its assumption (residuals of a trained f0 uncorrelated with small edits) held here; it is an assumption, not a guarantee, and is checked by test precision.
- Decision for R20 "nodata": prior judge, stationary mode.
- Caveat: the prior treats features as independent N(0,1) although linear/nonlinear/triple features are correlated (rho up to .95); the judge still held on test. Real data with stronger shift between prior and data is untested.

## R20 calibration — random walk on targeted queries (no LLM)
Benchmarks linear, nonlinear, triple, control; seeds 300-302; up to 4 targets per model (top1, then orders involving the top feature, closest first); 10 random-walk repeats per query; budget 400 passes; eps 0.08. A target is "single-edit" if one scale_shape on one feature passes the judge and flips it. Raw: results/r20_calibration.csv, results/r20_calib/queries.jsonl (work folder).

| condition | target stratum | queries | hit@50 | hit@100 | hit@200 | hit@400 |
|---|---|---|---|---|---|---|
| nodata (prior, stationary) | single-edit | 12 | 0.100 | 0.133 | 0.200 | 0.217 |
| nodata | coordinated | 30 | 0 | 0 | 0 | 0 |
| data (search n=2000) | single-edit | 10 | 0.12 | 0.18 | 0.24 | 0.26 |
| data | coordinated | 32 | 0 | 0 | 0 | 0 |

All hits are on linear; nonlinear, triple and control: 0 at every budget.
Reading: the random walk never reaches a target that needs coordinated edits, so H2 has a floor of 0. Before spending LLM calls we need an existence check for those targets (they may be truly robust conclusions): a data-using targeted gradient search (Heo-style, our targeted_grad) run once per query as an oracle of reachability.
Note: on linear seed 300 the walk flipped the target under the prior (search hit 0.9) but not on test (0.0): with features correlated at .95, prior importance (independent inputs) and test importance can disagree near ties. Conclusions under the prior should be restricted to margins that survive this, or the prior should carry the stored feature covariance.
