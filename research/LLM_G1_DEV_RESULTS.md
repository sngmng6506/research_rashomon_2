# LLM G1 dev pilot — GBCloud deepseek-v4-flash (nonlinear benchmark)

Protocol protocol/llm_g1_dev.json (NAM2 testbed, budget 600 passes ≈ 200 proposals per method, k=8 programs per call, 25 calls per LLM run), 6 jobs (tanh/relu × seeds 0-2), 300 LLM calls, 0 failures after serializing calls (GBCloud allows one in-flight request per key). Raw: results/llm_g1_dev (llm_masked prompts were not logged because of a config-merge bug, fixed afterwards; its metrics are complete). Development pilot, n = 6 jobs, conclusions within a job are not independent.

## Per-job means
| method | found (of 13.3 head-flippable) | faithful found | feasible proposals | faithful record share | intent match | median eps / head bound |
|---|---|---|---|---|---|---|
| llm_named | 11.2 | 10.0 | 112/200 | 0.39 | 0.09 | 2.95 |
| llm_masked | 11.3 | 10.0 | 108/200 | 0.36 | 0.12 | 2.91 |
| random_dsl | 12.2 | 8.8 | 44/200 | 0.32 | – | 5.28 |
| qd_dsl | 11.5 | 7.7 | 50/200 | 0.27 | – | 3.71 |
| targeted_grad | 8.3 | – | – | – | – | 6.92 |

Paired over jobs (W/T/L): found — LLM-named vs Random 0/4/2, vs QD 2/3/1; faithful found — vs Random 3/1/2, vs QD 4/1/1; named vs masked 1/3/2 (found), 1/2/3 (faithful).
Paired over conclusions found by both (lower eps first): LLM-named vs Random 46 lower / 4 tie / 16 higher; vs QD 32/0/31; LLM-masked vs Random 39/6/21; vs QD 35/1/27.

## Reading
1. Count of broken conclusions: LLM is not better than Random/QD at this budget (Random slightly ahead). Gradient is budget-starved at 600 passes (2 restarts).
2. Feasibility: LLM proposals survive repair 2.5x as often as random ones (56% vs 22%).
3. Tightness: on conclusions both break, LLM reaches lower eps than Random in 46 of 66 cases; versus QD it is even.
4. Faithful counterexamples: LLM finds slightly more conclusions with a faithful counterexample (10.0 vs 8.8 / 7.7), not decisive at n = 6.
5. Names do not matter: masked ≈ named, so the effect is not from the synthetic names that reveal the generating process.
6. Intent match stays low (9-12%; Sonnet partial 1.8%): the declared target rarely flips; most flips are incidental. The "readable intended counterexample" claim is unsupported so far.

## Next
- Diagnose intent mismatch (criterion vs prompt): e.g. give the LLM the measured importance of the parent and require target-specific programs; report a graded match (target flipped / direction of declared reduce-increase).
- Equalize the comparison on LLM-specific strengths with more jobs (seeds) before any claim; then a single strong-model run.
