# LLM G1 pilot — stopped early (partial, linear benchmark only)

Protocol protocol/llm_g1.json (claude-sonnet-5.5, k=8, reasoning low, budget 600 passes). Stopped by the user after 198 calls (USD 3.53) to save cost. Completed: llm_named on the 6 linear jobs; 2 nonlinear jobs partial (not analysed); llm_masked not started. Metrics below come from an offline exact replay of the logged responses (results/llm_g1/llm_logs, no API) together with Random/QD-DSL and targeted gradient at the same 600 passes (results/llm_g1_partial). n = 6 jobs: indicative only.

| method | found (of 2.83 head-flippable) | faithful found | feasible proposals | faithful record share | median eps |
|---|---|---|---|---|---|
| llm_named | 2.17 | 2.17 | 87/200 | 0.62 | 0.002 |
| random_dsl | 2.00 | 1.67 | 45/200 | 0.25 | 0.004 |
| qd_dsl | 2.00 | 2.00 | 40/200 | 0.28 | 0.002 |
| targeted_grad | 2.17 | (no edit records) | – | – | 0.019 |

Paired (W/T/L, 6 jobs): LLM vs Random found 1/5/0, faithful 2/4/0; LLM vs QD found 1/5/0, faithful 1/5/0.

Observations
- LLM proposals are feasible after repair about twice as often as random ones (43% vs 22-20%), and its counterexamples are more often faithful (repair share <= 0.5: 0.62 vs 0.25-0.28).
- Conclusion counts are the same as Random/QD/gradient: the linear benchmark has only ~2.8 flippable conclusions per job, so it cannot separate methods.
- Intent match is very low (1.8% of LLM entries): the declared target conclusion rarely flips; among 13 minimized LLM counterexamples only 1 flipped its own declared target, i.e. most flips were incidental.
- Valid-program rate 100% after the prompt format fix.

Not yet tested: nonlinear benchmark (where conclusions are many), name masking, cheaper vs stronger LLM.
