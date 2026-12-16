# R17 — FunSearch started from the random walk

Protocols: protocol/r17_evo.json, protocol/r17_test.json (locked before evolution). GBCloud deepseek-v4-flash, 300 samples, 0 quota failures. Test on fresh seeds 30-49 (160 models), test-split scoring, CPU only. The first test process died silently during a worker restart after selection; the test phase was rerun with the saved chosen strategy (selection is deterministic and already recorded in results/r17_test/selection.json).

## Evolution and selection
- Random-walk seed 0.092 on evolution instances; best evolved 0.111.
- Selection: only 2 of 8 top programs beat the random walk on selection seeds; chosen 3de33ba33e 0.198 vs random walk 0.163 (G1 PASS).

## Gates
| gate | result |
|---|---|
| G1 selection margin >= 0.01 | PASS (+0.035) |
| **G2 in-distribution vs random walk (>= 28/40, CI > 0)** | **FAIL: 20/20 split, -0.008 [-0.025, +0.010]** |
| G3 transfer (>= random walk - 0.01) | PASS linear 0.254 vs 0.224; triple 0.130 vs 0.107 |
| G4 control | PASS (0.0) |
Kill rule triggered: in distribution, LLM evolution did not find gains beyond small-step chaining.

## Other comparisons (reported)
| comparison | in-distribution (40) | transfer (80) |
|---|---|---|
| R17 vs random walk | -0.008 [-0.025, 0.010] | **+0.026 [0.016, 0.037]**, 47/4/29 |
| R16 vs random walk | 0.000 [-0.020, 0.020] | **+0.031 [0.018, 0.045]**, 49/4/27 |
| R17 vs QD / hand / random | +0.071 / +0.059 / +0.048 (all CI > 0) | – |

## Means
| split | R17 | R16 | random walk | random | QD | hand |
|---|---|---|---|---|---|---|
| in-distribution score | 0.145 | 0.152 | 0.152 | 0.097 | 0.073 | 0.085 |
| conclusions broken (of 11.8) | 2.17 | 2.77 | 2.35 | 1.82 | 1.50 | 1.77 |
| transfer score | 0.192 | 0.197 | 0.165 | 0.114 | 0.099 | 0.097 |

## Reading across R16, R16-ext and R17
1. Robust: LLM-evolved strategies beat random search, weights-only QD and the hand heuristic on every fresh seed set (R16 test, R16-ext, R17).
2. In distribution, neither evolved strategy beats the random walk reliably: R16 +0.024 on seeds 10-29, 0.000 on seeds 30-49; R17 -0.008. The random walk is the strong baseline the main gain reduces to.
3. On the transfer benchmarks (linear, triple; unseen during evolution) both evolved strategies beat the random walk with CI above 0 (+0.026, +0.031) on seeds 30-49. Conclusion targeting appears to help most where the redundancy structure differs from the evolution set. This was a reported comparison, not a pre-registered gate.
4. Starting evolution from the random walk did not produce a better strategy than starting from random (R17 ≈ R16).
