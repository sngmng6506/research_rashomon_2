# R16 extended test — fresh seeds 10-29 and the random-walk control

Protocol protocol/r16_test_ext.json (frozen R16-EVO-1 strategy, no selection; random_walk comparator and gate F5 added before running). 160 test models (40 in-distribution, 80 transfer, 40 control), test-split scoring. results/r16_test_ext/.

## Gates
| gate | result |
|---|---|
| F2 vs QD (>= 28/40, CI > 0) | PASS 37/40, +0.095 [0.070, 0.120] |
| F2 vs hand heuristic | PASS 37/40, +0.077 [0.059, 0.096] |
| (vs random seed) | 33/40, +0.094 [0.067, 0.122] |
| **F5 vs random walk** | **FAIL (by one win): 27/40 (1 tie), +0.024 [0.002, 0.046]** |
| F3 transfer (>= QD - 0.01) | PASS linear 0.225 vs 0.133; triple 0.146 vs 0.058 |
| F4 control found <= 0.5 | PASS 0.0 |

Transfer vs random walk (reported, no gate): 47/80 wins, 3 ties, +0.015 [0.003, 0.027].

## Means
| split | method | score | conclusions broken | candidates passing |
|---|---|---|---|---|
| in-distribution | evolved | 0.158 | 2.80 / 11.4 | 143 |
| | random walk | 0.134 | 2.12 | 255 |
| | hand / random / QD | 0.080 / 0.064 / 0.063 | 1.82 / 1.18 / 1.20 | 18 / 43 / 43 |
| transfer | evolved | 0.186 | 2.50 / 10.3 | 147 |
| | random walk | 0.171 | 2.16 | 261 |
| | hand / QD / random | 0.103 / 0.095 / 0.092 | 2.20 / 1.34 / 1.55 | 13 / 51 / 51 |

Conclusions broken, evolved vs random walk (in-distribution, paired): +0.68 per model [0.30, 1.07], 21 wins / 14 ties / 5 losses.

## Reading (per the locked rule)
- The first-run result replicates on 40 unseen models: the evolved strategy clearly beats random, QD and the hand heuristic in and out of distribution, and stays at zero on control.
- F5 fails by one win, so by the pre-registered rule the evolved strategy's advantage is attributed mainly to small-step chaining inside the Rashomon set: the random walk recovers about 75% of the gain over random search (0.064 -> 0.134 of 0.064 -> 0.158).
- A residual, statistically positive advantage remains (score +0.024, CI above 0; +0.68 conclusions per model; transfer +0.015, CI above 0) while the evolved strategy tries roughly half as many passing candidates as the random walk: its conclusion targeting and history reuse make each step more productive. This is a secondary observation, not a passed gate.
- Implication: the main discovered principle (stay inside the set by small edits and chain accepted candidates) is simple enough to state by hand once known. The LLM's contribution in this run is having found it automatically plus a modest targeting gain.
