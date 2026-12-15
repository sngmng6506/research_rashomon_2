# R16 — FunSearch-evolved Rashomon search strategy (first run)

Protocols: protocol/r16_evo.json (evolution), protocol/r16_test.json (selection + test, gates locked before evolution finished and before any test scoring). RD5 (no repair, data only for testing) and RD6 (strategy sees weights, conclusions, DSL and pass/fail + flips only).

## Run facts
- LLM: GBCloud deepseek-v4-flash, one request in flight. Evolution stopped at 237 of 300 planned samples because the provider's daily call quota was reached (403 quota_txn_daily); continuing would have escalated blocks. Deviation recorded in results/r16_evo/manifest.json. Run 1 (46 samples) was aborted earlier for an RNG-API bug (results/r16_evo_run1_rng_bug).
- Best evolution score 0.140 (seed 0.052, hand heuristic 0.037 on the evolution instances).
- Selection (top 8 distinct programs re-scored on seeds 200-202): chosen 90f5a5dd30, selection score 0.225 vs seed 0.147. Code: results/r16_test/chosen_strategy.py.
- Test: CPU only, frozen strategies, test split never seen by search or strategy. 20 in-distribution instances (nonlinear, tanh/relu × seeds 0-9), 40 transfer (linear, triple), 20 control.

## Gates
| gate | result |
|---|---|
| F1 selection margin >= 0.02 over seed | PASS (+0.078) |
| F2 vs QD (>= 14/20 wins, CI > 0) | PASS (19/20, +0.082 [0.047, 0.120]) |
| F2 vs hand heuristic | PASS (14/20, +0.045 [0.012, 0.075]) |
| (vs Random seed, reported) | 14/20, +0.058 [0.029, 0.086] |
| F3 transfer linear (>= QD - 0.01) | PASS (0.246 vs QD 0.196) |
| F3 transfer triple | PASS (0.153 vs QD 0.082) |
| F4 control found <= 0.5 | PASS (0.10) |

## Test means (test split)
| split | method | score | conclusions broken | candidates passing (search) |
|---|---|---|---|---|
| in-distribution | evolved | 0.146 | 2.95 / 13.5 | 136 |
| | random (seed) | 0.089 | 1.85 | 44 |
| | QD (weights-only) | 0.064 | 1.45 | 44 |
| | hand heuristic | 0.102 | 2.40 | 18 |
| transfer (linear+triple) | evolved | 0.200 | 2.52 / 10.2 | 146 |
| | random / QD / hand | 0.128 / 0.139 / 0.100 | 1.82 / 2.00 / 2.38 | 51 / 53 / 15 |
| control | evolved | 0.006 | 0.10 / 7.0 | 127 |
| | others | 0 | 0 | 10-48 |

## What the evolved strategy does (read from its code)
1. Targets unbroken conclusions parsed from their keys.
2. Uses gentle paired rescaling (shrink the more important feature by 0.85-0.93, enlarge the other by 1.07-1.15) instead of large edits, so most candidates pass the epsilon test (136 vs 44 for random, 18 for the hand heuristic).
3. Builds on accepted candidates as parents, so small steps accumulate inside the Rashomon set (a random walk with targeted drift).
4. Reuses history: strengthens near-misses (passed, no flip) and weakens successful flips to lower their loss increase.
5. Separate tactics for top-1 and sign conclusions (unit-level sign changes, smoothing).

## Limits
- Absolute coverage stays low without repair: ~3 of 13.5 conclusions broken per in-distribution model (NAM2 with repair: 12.5). Pure weight editing remains hard.
- One evolution run, one LLM, stopped early; synthetic data, small NAMs; selection seeds differ in difficulty from evolution seeds.
- Data-fitting references (repair-DSL, gradient, retraining) not rerun under RD5/RD6 scoring.
- Control has 2 counterexamples in 20 models (passes F4 but is not zero).
