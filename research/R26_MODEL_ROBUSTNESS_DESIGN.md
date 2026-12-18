# R26 design: model robustness of the R25 attribution result (haiku 5.5 sub-agents)

Status: design, not run, not locked. Written 2026-12-18 before any haiku arm exists. Lock by adding protocol/r26_haiku.json and its sha256 before the first call.

## Question
Does the R25 outcome (does the math-hinted LLM proposer beat the same-information non-LLM planner at equal budget?) hold when the LLM is claude-haiku-5.5 instead of Opus (sub-agent) and deepseek-v4-flash? A method that is valid should not depend on one model; a gain that vanishes with a cheaper model points to model-specific ability, a gain that appears for every model while the planner matches it points to the information, not the LLM.

## Fixed (identical to protocol/r25_attribution.json; no change allowed)
- Models: nonlinear 400/401, triple 400/401, linear 400; n_per_split 2000, hidden 16, f0_steps 6000, lr 0.01, tanh.
- Targets: target_rule of R25 (importance order/top1, direction sign, shape thr/peak/mono, decision dec; 10 decision points, decision_seed 7), cap +30% validation loss.
- Budget 36 passes, accounting (validation computations free, each labelled validation loss evaluation = 2 passes), masked feature names x0..x5, one final test check.
- Non-LLM arms are not rerun: planner, proxy_es, rw36, rw400, head_exact reuse the R25 outputs (same seeds). If R25 non-LLM outputs are missing, rerun them first and report that.
- Information boundary RD6: the proposer sees weights, the conclusion list, the DSL, math hints identical to R25 and per-candidate pass/fail plus validation loss as in R25; no data statistics beyond what R25 exposed.

## New arms (only difference: the LLM)
| Arm | Model | Calls | Replicates |
|---|---|---|---|
| haiku_math | claude-haiku-5.5, masked, via sub-agent | llm_k 6, llm_calls 3 as in R25 | 1 per target (R25 value); 2 more on the same targets if budget allows, reported separately |
| haiku_math_named | same, real feature names | same | only on the targets where haiku_math or opus_math flips something |

Each sub-agent receives the R25 prompt verbatim, runs in a fresh context, one target per sub-agent, up to 5 in parallel; no sharing of results between sub-agents. Record model id, prompt hash, full response, token counts and cost per target in results/r26_haiku/ (jsonl). Do not retry a failed proposal with a modified prompt; an invalid proposal counts as in R25 (costs a pass). Any API error is retried once with the same input and logged.

## Primary test (pre-registered)
Per target with at least one equal-budget method flipping it, reusing the R25 rule: haiku wins if its validation eps is lower than the best of planner and median proxy_es (no flip = cap). One-sided sign test over informative targets.

## Decision rule (stated before running)
Let W_opus and W_haiku be the win fractions among informative targets.
- Robust LLM advantage: both W >= 0.70 and sign test p < 0.05 for both. Claim "LLM planner beats the same-information planner for two model tiers".
- Information, not LLM: both W <= 0.50. Report the planner as the headline; LLM is a convenience.
- Model-dependent: W_opus >= 0.70 and W_haiku <= 0.50. Report as capability threshold; do not claim general LLM benefit; consider a stronger-model-only statement.
- Otherwise inconclusive: add targets (new models 402+, fresh seeds) before deciding.
These thresholds mirror R25; changing them after seeing haiku results is not allowed.

## Secondary (reported, not gated)
Test-verified eps and flip rate per arm; named vs masked; invalid-proposal rate; cost and tokens per informative target for haiku vs Opus vs deepseek (cost-effectiveness, the reason for haiku); agreement of per-target winners across models (Cohen's kappa).

## Risks and controls
- Sub-agent prompt leakage: sub-agents must not read results/ or protocol files; the prompt is generated per target by the runner, nothing else.
- Opus arm was also run as a sub-agent while haiku is too, so any harness effect is shared; deepseek was an API arm, so compare haiku to Opus first.
- Small n (5 models x targets): report per-model results and CIs; do not pool across benchmarks if the sign changes.
- Token limit: run one benchmark model at a time, log completed targets so a stop is resumable (skip targets with a saved response; never rerun a completed one).

## Needed before launch
1. R24/R25 runner code and the existing R25 results (not in this repository).
2. The exact R25 LLM prompt and hint text, hashed into the lock file.
3. Confirmation that claude-haiku-5.5 is reachable as a sub-agent in the runtime.
