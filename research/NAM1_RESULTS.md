# NAM1 — Rashomon-set construction for NAMs, conclusion robustness (development run)

Protocol protocol/nam1.json (gradient config tuned on dev seed 99 before locking), code commit 654a964, 18 jobs (3 benchmarks × tanh/relu × 3 seeds), 6000 passes per method. Edit space: all NAM weights (W, C, V) and per-unit/per-feature activations. Reference: exact eps* of the head-only sub-class (upper bound on NAM eps*). Raw: results/nam1/{runs,conclusions}.csv, records.json (297 minimized DSL records).

## Results (means per job)
| bench | method | flippable (head) | found | le_head | median eps found | median repair share |
|---|---|---|---|---|---|---|
| linear | qd_dsl | 11.0 | 4.7 | 4.3 | 0.000 | 0.88 |
| linear | targeted_grad | 11.0 | 7.2 | 5.0 | 0.000 | – |
| linear | retrain / dropout | 11.0 | 4.0 / 5.0 | 0 / 0.2 | 0.051 / 0.009 | – |
| nonlinear | random_dsl | 17.3 | 16.3 | 13.8 | 0.000 | 0.59 |
| nonlinear | qd_dsl | 17.3 | 16.7 | 14.3 | 0.000 | 0.80 |
| nonlinear | qd_dsl_r20 | 17.3 | 6.0 | 2.2 | 0.010 | 0.88 |
| nonlinear | targeted_grad | 17.3 | 16.5 | 13.2 | 0.000 | – |
| nonlinear | retrain / dropout | 17.3 | 4.8 / 4.2 | 0 / 0 | 0.067 / 0.047 | – |
| control | all | 3.2 | ≤3.0 | ≤3.0 | ~0 | – |

Paired (found): QD vs Random no difference (nonlinear W2 T4 L0, linear W1 T3 L2); strong repair (r20) worse than weak repair in every benchmark (fewer candidates per budget); QD vs tuned targeted gradient: linear 1/1/4 (gradient better), nonlinear 1/3/2; QD vs retrain: nonlinear 6/0/0. No method found a counterexample strictly below the head-class bound, and almost none where the head class is robust (beyond_head ≤ 0.33).

## Diagnosis — the setup, not the methods, dominates these numbers
1. **f0 is not optimal on the data split D.** f0 is trained on the train split, the set and conclusions are defined on the search split. Refitting the output layer on D alone (no edit) lowers loss by 6.0% on average and already flips 28/352 conclusions; head-class eps* is often negative. Most counterexamples have eps floored at 0 (median 0) and come from fitting D better than f0, not from equal-performance alternatives.
2. **Repair, not the edit, drives the change.** Median repair share 0.6-0.9 even with head-only repair. Edit records are therefore not yet a faithful explanation of why a conclusion flips.
3. **Trivial conclusions.** 182/352 order conclusions involve a feature with importance share < 5%; flipping them is not informative.
4. Weak repair produces many val-invalid candidates (≈30% of DSL archive), i.e. overfitting to D.

## What survives
- Pipeline works end to end: full-weight + activation DSL, exact head-class reference, 4-layer records, minimization (mean minimal program length ≈ 1.0-1.8 commands), template summaries.
- On redundant benchmarks DSL search and targeted gradient find many more flipped conclusions than retraining or dropout (nonlinear: ~16 vs ~4-5), on the same budget.
- Control benchmark has far fewer flippable conclusions (3.2 vs 11-17), as expected.

## Required protocol changes (NAM2)
- Define the Rashomon set and conclusions on the split f0 was trained on, with f0 trained to convergence there (or refit f0 on D first); keep a held-out split only for validity. Report the repair-only flips as a baseline and subtract them.
- Restrict conclusions to features with importance share ≥ 5% (orders and signs).
- Record compensation explicitly (which features absorbed the removed reliance) and report a "faithful" subset with repair share below a LOCKed threshold.
- Keep tuned targeted gradient as the main numerical comparator; it matches or beats the non-LLM DSL proposers.
