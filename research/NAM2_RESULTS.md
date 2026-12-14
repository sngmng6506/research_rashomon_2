# NAM2 — fixed setup (development run, no LLM)

Protocol protocol/nam2.json (gradient re-tuned on dev seed 99: mu=1, lr=0.003), code commit a444ec1, 18 jobs, 6000 passes per method. Changes from NAM1: Rashomon set and conclusions on f0's training split with f0 finished by an exact output-layer refit; order conclusions only between features with importance share >= 5%; repair-only baseline excluded; faithful subset = counterexamples with repair share <= 0.5. Raw: results/nam2/.

## Fixes verified
- Repair-only flips: 0 in every job (NAM1: 28/352).
- Control benchmark: 0 head-flippable and 0 found conclusions for every method (NAM1: ~3 per job).
- Conclusions per job: 7 (linear, control), 14.3 (nonlinear); eps of counterexamples now > 0.

## Results (means per job; found = nontrivial conclusions with a val-valid counterexample within eps 0.08)
| bench | method | head-flippable | found | faithful found | median eps |
|---|---|---|---|---|---|
| linear | random_dsl / qd_dsl | 2.83 | 2.0 / 2.0 | 2.0 / 2.0 | 0.000 / 0.001 |
| linear | targeted_grad | 2.83 | 2.83 | – | 0.013 |
| linear | retrain / dropout | 2.83 | 2.0 / 0.33 | – | 0.068 / 0.019 |
| nonlinear | random_dsl / qd_dsl | 13.33 | 12.5 / 12.5 | 12.5 / 12.33 | 0.011 / 0.010 |
| nonlinear | qd_dsl_r20 | 13.33 | 4.17 | 2.67 | 0.062 |
| nonlinear | targeted_grad | 13.33 | 13.0 | – | 0.011 |
| nonlinear | retrain / dropout | 13.33 | 3.17 / 0.33 | – | 0.075 / 0.037 |

Paired on found (W/T/L over 6 jobs): QD vs dropout nonlinear 6/0/0, linear 5/1/0; QD vs retrain nonlinear 6/0/0; QD vs Random 0/6/0 linear, 1/4/1 nonlinear; QD vs tuned targeted gradient linear 0/2/4, nonlinear 0/3/3; weak vs strong repair: strong worse in every nonlinear job.

Conclusion level (all 170 conclusions): median eps_found / eps_head among conclusions found: targeted_grad 1.46, qd_dsl 1.82, random_dsl 2.23, qd_dsl_r20 11.1, retrain 38.7. Counterexamples strictly below the head-class bound: targeted_grad 2, every other method 0.

Records: 149 minimized DSL counterexamples, 42 with repair share <= 0.5; mean minimal program length 1.0-1.5 commands.

## Interpretation
1. Standard Rashomon exploration misses most counterexamples: on nonlinear redundancy, retraining finds 3.2 and dropout 0.3 of 13.3 flippable conclusions; edit search and tuned targeted gradient find 12.5-13.0.
2. Non-LLM DSL search ≈ tuned targeted gradient in how many conclusions it breaks; the gradient finds them at smaller eps (ratio to head bound 1.46 vs 1.82).
3. QD = Random on count; QD slightly tighter eps (1.82 vs 2.23).
4. The exact head-class bound is almost never beaten: for NAMs, reweighting existing hidden units under the loss constraint is already near the easiest counterexample. Full-weight/activation edits do not buy tighter eps here; their possible value is in faithful, readable mechanisms (42/149 records faithful).
5. Faithful counterexamples exist for nearly every conclusion DSL breaks (nonlinear 12.3/12.5), although the median record is not faithful (repair share 0.58-0.75).

## Implications for the LLM step
- An LLM proposer cannot be justified by count or eps on NAMs: tuned gradient and the exact head bound already reach them. The testable LLM claim is the share of faithful, short counterexamples and whether their stated intent matches the measured effect, at an equal evaluation budget to Random/QD-DSL.
- Keep NAM2 protocol and conclusions as the fixed testbed for the LLM pilot (G0/G1), then move to MLP/anomaly detection where no head-class bound exists.
