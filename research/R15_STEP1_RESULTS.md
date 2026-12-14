# R15 step 1 — non-LLM comparators (development run)

Protocol: protocol/step1.json (sha256 ab3fa39f…), code commit fcf078b, run hash in results/step1/manifest.json. 3 benchmarks × 4 activations × 3 seeds = 36 jobs, budget 6000 passes per method. Development run, not confirmatory; no LLM. Raw rows: results/step1/runs.csv.

## Checks that passed
- Unit tests 8/8: analytic gradients, function-preserving DSL edits, invalid-program rejection, packing.
- Oracle recovery (linear class, head-only pair search vs exact T3): 94.8% at 250 steps, 98.7% at 3000. Measured D_PQ/D_P = 4.56 vs theoretical (1-rho)^(-1/2) = 4.47.
- S3 control: with no redundancy every method has N_pred@0.2 = 1 and DSL D_pred (0.206) stays below the head-only slack scale D_P (0.22); the metric does not report spurious diversity.

## Results (means over 12 runs per benchmark; D normalized by label s)

| bench | method | Q use | D_pred | N_pred@0.1 | N_rel@0.1 | val valid / invalid |
|---|---|---|---|---|---|---|
| linear | random_dsl | free | 1.057 | 121.4 | 12.0 | 246.8 / 4.4 |
| linear | qd_dsl | free | 1.403 | 139.3 | 15.3 | 240.7 / 7.6 |
| linear | retrain | free | 0.533 | 44.9 | 16.1 | 44.8 / 3.3 |
| linear | dropout | free | 0.164 | 2.4 | 1.3 | 956.5 / 2.8 |
| linear | pair_grad | aware | 0.326 | 6.8 | 3.0 | 7.3 / 4.8 |
| linear | ens_grad | aware | 0.274 | 6.4 | 2.8 | 8.2 / 3.8 |
| nonlinear | random_dsl | free | 1.789 | 150.8 | 29.3 | 221.5 / 7.8 |
| nonlinear | qd_dsl | free | 1.921 | 153.7 | 38.9 | 215.5 / 11.7 |
| nonlinear | retrain | free | 1.093 | 11.2 | 2.7 | 10.3 / 0.6 |
| nonlinear | dropout | free | 0.119 | 1.3 | 1.0 | 901.9 / 0.0 |
| nonlinear | pair_grad | aware | 0.634 | 8.8 | 4.4 | 8.1 / 3.9 |
| nonlinear | ens_grad | aware | 0.627 | 9.5 | 4.4 | 9.3 / 2.7 |
| control | qd_dsl | free | 0.207 | 33.3 | 1.4 | 216.3 / 8.8 |

Head-only exact oracle D_pred (reference, not budget-matched): linear 0.973, nonlinear 1.710, control 0.257.

## Answers to the pre-stated questions
- S1 QD vs Random (paired, 12 runs): QD improves the descriptor it selects on: N_rel@0.1 wins 9/12 (linear), 11/12 (nonlinear), ties in control. No difference in D_pred (6/6 split in every benchmark).
- S2 DSL vs gradient: **void — comparator inadequate.** Q-aware gradient search over all layers stayed below the head-only oracle, which is impossible for an adequate optimizer of a superset class. Diagnostic on an out-of-protocol seed (99, tanh, q_audit, search feasibility only): at the locked mu=50 pair search gives D/s 0.22 (linear) / 0.37 (nonlinear) vs head oracle 1.42 / 1.72; with mu=5-10, 1500 steps it reaches 4.9-6.4 / 6.1-10.2. The locked penalty was too stiff. Step 1 therefore says nothing about DSL vs tuned gradient; if anything the diagnostic suggests Q-aware gradient search reaches far larger Q-diameters than the Q-free DSL.
- S3 control: passed (above).
- S4 repair survival: about 96-97% of DSL proposals are val-valid after repair; random programs are never syntactically invalid by construction. At 23 passes per proposal, 6000 passes ≈ 260 proposals.

## Limitations and open risks
- Repair (head refit + 20 Adam steps) makes almost every edit feasible; whether diversity comes from the edit or from where repair lands is not separated. A repair-only ablation (perturb f0, repair) is needed.
- Coverage counts favor methods that emit many candidates per budget (DSL ≈ 250 vs gradient ≈ 12); this is the declared equal-budget metric but must be reported alongside diameter.
- Gradient candidates still fail validation often even with the search margin.
- Synthetic data, small MLPs, 3 seeds.

## Next (step 1b), before any LLM comparison
1. Tune the gradient comparators on development seeds disjoint from evaluation seeds (grid over mu, lr, steps within the same pass budget); acceptance: head-only variant recovers >= 95% of the head oracle on dev seeds.
2. Add repair-only ablation and an exact-head method row.
3. Re-run with new locked protocol and new evaluation seeds.
