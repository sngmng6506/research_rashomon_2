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

## R21 — robustness by conclusion type (no LLM)
NAM tanh, 4 benchmarks x seeds 300-302, audit = importance, direction, shape, decision (10 prior operating points, tau = prior median of f0). Per conclusion: data-using existence oracle (affine reshaping ES, 1500 evals, search split) and label-free random walk (prior stationary judge, 5 runs x 400 passes), both verified on test. 257 conclusions that also hold on test. Raw: results/r21_types/conclusions.jsonl, results/r21_by_type.csv (work folder).

| type | n | oracle breaks | rw breaks (mean of 5) | rw breaks (any of 5) |
|---|---|---|---|---|
| top1 | 9 | 0.111 | 0.044 | 0.111 |
| order | 48 | 0.062 | 0.025 | 0.062 |
| sign | 41 | 0 | 0.005 | 0.024 |
| mono | 26 | 0.038 | 0.138 | 0.192 |
| thr | 10 | 0.300 | 0.420 | 0.800 |
| peak | 6 | 0 | 0 | 0 |
| dec | 117 | 0.094 | 0.062 | 0.068 |

Oracle x rw (any): both 10, oracle only 9 (8 decision, 1 order), rw only 16 (mostly mono/thr in nonlinear/triple), neither 222.
Reading: threshold-location conclusions are the least robust (broken in 8 of 10 models by some run); sign conclusions are robust. The affine-reshaping oracle is not a valid existence check for shape conclusions (it cannot create non-monotone pieces; rw breaks 16 it misses). Existence must be the union of methods, and "not found" stays "not found".

## R22 pilot — targeted LLM on conclusions with known reachability (GBCloud deepseek-v4-flash)
Queries taken from the first R21 rows available (all linear): 6 reachable (oracle breaks) and 5 controls. Targeted search, prior stationary judge, budget 80 passes, 4 proposals per call; symbolic view with real feature names vs weights view with x0..x5. Two runs of the same queries overlapped (a duplicate process), so some queries have two replicates. 249 LLM calls. Raw: results/r22_pilot/queries.jsonl.

| query | llm_symbolic | llm_weights | rw (400, untargeted) |
|---|---|---|---|
| linear 300 top1:2 | 1.0 | 1.0 | 0.4 |
| linear 300 order:2>0 | 0.0 | 0.0 | 0.4 |
| linear 300 dec:8+ | 0.0 | 0.0 | 0.0 |
| linear 301 dec:8+ | 1.0 | 0.5 | 1.0 |
| linear 302 dec:8+ | 1.0 | 0.0 | 1.0 |
| linear 302 mono:4+ | 0.5 | 0.5 | 0.4 |
| mean | 0.583 | 0.333 | 0.533 |

Controls: 0 test hits in 8 runs. Mean passes to a test hit: symbolic 30, weights 23 (budget 80 vs rw 400).
Reading (6 queries, one benchmark; not evidence either way): symbolic >= weights on every query; LLM at 80 passes about matches rw at 400; no LLM win where rw fails (linear 300 dec:8+ missed by all). Weights view twice flipped order:2>0 under the prior but not on test (correlated pair, prior importance assumes independence).

## R23 — context-free Opus 5.5 sub-agents as proposer (no API cost)
Queries: the 9 R21 conclusions that the data-using oracle broke on test while the label-free random walk missed them in 5 of 5 runs. Proposer: a new general-purpose sub-agent per round (no conversation context), allowed two tool calls (read the prompt file, write the answer file); all 27 agents used exactly 2. Same prompt as R22 (symbolic view, real feature names), 6 proposals per call, 3 calls per query, prior stationary judge, verified on test. Harness: run_r23_agent.py (file-driven, replays answers deterministically). Raw: results/r23_agent/results.json, prompts and answers in /tmp/r23_io (not kept).

Result: 0 of 9 targets flipped (search or test). 162 proposals, 0 invalid, 26 passed the judge (16%).

Check of the query set: the oracle's counterexamples for all 9 targets fail the label-free judge: rms_prior(f - f0) / sqrt(eps L0) = 1.09 to 3.50, while their search-split loss increase is 4.0-7.3%. So these targets were labelled reachable under the labelled judge but are not shown reachable under the judge the searchers used; 0/9 for random walk and Opus does not say which proposer is better. Pre-registered reading ("Opus 0-1 -> model size is not the bottleneck") does not apply: the query set was invalid.
Cause: the independent N(0, I) prior differs from the data distribution (correlated features, non-Gaussian marginals), so rms under the prior overstates the change where data are sparse. Next: covariance-aware prior from stored training statistics, then relabel reachability with an oracle using the same judge as the searchers, and select targets reachable under that judge but missed by the random walk.

## R24 — does target-specific math help? valid/test setting, min-loss objective (exploratory)
Setting (proposed RD12, not yet recorded as a decision): auditor has validation (search split) and test (val split); objective per target = smallest validation loss increase among candidates that flip it (cap +30%); every tried candidate is reported to the proposer with its validation loss increase and flips; conclusions computed on validation inputs; best candidate verified once on test. Proposer: context-free Opus 5.5 sub-agent per round (30 agents, all used exactly 2 tool calls), 3 rounds x 6 proposals = 36 passes. Arms: sym (symbolic view) vs math (sym + target quantities and exact edit effects, wsp/math_hints.py). New op shift_input. Same real feature names in both arms. Random walk with the same judge: 20 runs at 36 passes and 20 at 400 passes. Raw: results/r24_agent/results.json, results/r24_agent/r24_rw_baseline.csv.

Loss increase needed to flip the target (validation / test, flip confirmed on test):

| target | sym (36) | math (36) | rw 36: runs that found it | rw 400: found, median test | rw 400: best of 20 runs (test) |
|---|---|---|---|---|---|
| triple 302 dec:8+ | 8.5% / 9.0% | 5.9% / 5.6% | 1 of 20 | 11 of 20, ~13% valid | 7.1% |
| nonlinear 300 dec:0- | none | 17.6% / 16.1% | 1 of 20 | 5 of 20, ~25% valid | 10.7% |
| nonlinear 301 order:2>4 | 10.5% / 10.9% | 8.3% / 8.4% | 1 of 20 | 4 of 20, ~16% valid | 13.6% |
| triple 301 dec:5- | none | none | 0 | 0 | none |
| nonlinear 301 thr:0 | 1.5% valid, not on test | 1.5% valid, not on test | flips on valid, 0 on test | flips on valid, 0 on test | none on test |
(linear 300 order:2>0 was not a validation conclusion and was dropped.)

Reading (one run per arm, 4 usable targets, synthetic data; development evidence only):
- math <= sym on every target that anyone broke on test (5.6 vs 9.0, 16.1 vs none, 8.4 vs 10.9).
- At equal budget (36 passes) the random walk found these flips in 1 of 20 runs; the LLM arms found 3 (math) and 2 (sym) of 4.
- With 11x the budget (400 passes), the random walk's typical run needed more loss than the math arm on all 3; its best of 20 runs (8,000 passes in total) beat math on 1 of 3 (dec:0-: 10.7% vs 16.1%).
- Threshold-location flips on validation did not carry to test for any method: location conclusions need a tolerance tied to how well validation pins the location (bootstrap), or they report noise.
