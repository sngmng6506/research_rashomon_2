# R16 — FunSearch for Rashomon-set exploration strategies

Status: design, not implemented. Implements RD4. Values marked LOCK are fixed before any test-set result is seen.

## Question
Can an LLM, used FunSearch-style (Romera-Paredes et al., Nature 625:468-475, 2024), discover a search STRATEGY for constructing the epsilon-Rashomon set of a trained model that, once frozen and run without any LLM, breaks more of the model's conclusions, at smaller eps and with more faithful counterexamples, than Random/QD-DSL, tuned gradient search and hand-designed heuristics on unseen models and data?

Why this shape: per-edit LLM proposals (LLM G1 pilots) matched Random/QD on count, cost money per run and hit provider concurrency limits, but showed structural signal (2.5x feasibility, smaller eps than Random). FunSearch moves the LLM offline: it writes code once; the frozen strategy is free to rerun and can be compared under identical conditions.

## Problem specification (FunSearch "specification")

### Skeleton (fixed, human-written)
The existing NAM2 archive loop (wsp/nam_methods.dsl_search): budget in passes, edit DSL over all weights and activations, shared repair (head refit of untouched features), feasibility cap eps_search, 4-layer records. Only the proposer changes.

### Evolved function (written by the LLM)
```python
def propose(state, rng) -> list[tuple[int, list[dict]]]:
    """Return a batch of (parent_index, program) pairs, program in the DSL."""
```
`state` is a read-only object exposing P-side information only:
- `d, h`, feature correlation matrix on D, f0 activations per feature
- f0 importance shares and directions; current archive members' shares, directions, eps
- conclusions with status (broken / unbroken, best eps so far)
- outcome history: program, parent, measured eps, importance delta, flips, repair share, rejection reason
- remaining budget
No access to validation data, the head-class oracle, Q, or labels beyond what the skeleton reports. Seed program: the Random-DSL proposer.

### Evaluator (score of a strategy)
Run the skeleton with the strategy on each instance of a set; per instance with head-flippable conclusions H:
coverage-tightness C = (1/|H|) * sum over c in H of 1[found_c] * (1 - eps_c / eps_search)
faithful share F = fraction of H with a counterexample whose repair share <= 0.5
score = mean over instances of (C + lambda * F), lambda = 0.25 (LOCK). Invalid programs and exceptions cost budget like any proposal; a strategy that crashes or exceeds the time limit scores 0 on that instance.

### Programs database (as in FunSearch)
Islands (4), each keeps scored programs clustered by score signature; prompts use best-shot prompting (2 higher-scoring programs from one island, ordered by score, as propose_v0/propose_v1; the LLM writes propose_v2); periodic reset of the weaker half of islands from the best islands. Sampling budget: up to N_samples LLM calls (LOCK, e.g. 300 dev run).

### Safety of LLM-written code
AST whitelist (no import except math/numpy names passed in, no attribute names starting with '_', no open/exec/eval/compile/getattr/globals), executed in a separate process with CPU-time and memory limits and no network; output validated by the DSL validator.

## Data splits (no test leakage)
| split | instances | use |
|---|---|---|
| evolution (dev) | nonlinear benchmark, tanh/relu, seeds 100-102 | scores that drive evolution |
| selection | nonlinear, seeds 200-202 | pick the final program among top-k per island |
| test (in-distribution) | nonlinear, seeds 0-9 | primary comparison |
| test (shift) | linear, control, new "triple" benchmark (three features share one latent), seeds 0-9 | generalization |
| test (architecture, later) | MLP or NAM with other width | generalization |
Budget per instance during evolution 600 passes; at test 600 and 6000 (LOCK both reported).

## Comparators at test (equal passes)
Seed (Random-DSL), QD-DSL, tuned targeted gradient (re-tuned on dev seeds), retrain, dropout, a hand-designed correlation heuristic written before seeing test results (for each correlated pair, suppress/rescale one member and let repair transfer reliance), per-edit LLM proposer (G1 dev pilot setting) as the expensive reference.

## Gates (thresholds LOCK before test)
- F0 pipeline: mock LLM evolution runs end to end; sandbox rejects forbidden code.
- F1 evolution works: best selection-set score > seed score by a locked margin.
- F2 in-distribution: evolved strategy beats QD-DSL and the hand heuristic on paired test seeds (>= 7/10 W on score, paired interval excludes 0).
- F3 transfer: no loss vs QD on shift benchmarks; control benchmark must stay at ~0 found.
- Kill: if the hand heuristic or QD matches the evolved strategy on test, report negative; the contribution becomes the testbed, oracle and record schema.

## What the paper would claim if gates pass
1. Conclusion-level robustness eps*(C) for Rashomon sets of trained networks, with an exact head-class upper bound.
2. Standard Rashomon exploration (retraining, dropout) misses most conclusion counterexamples (NAM2 evidence).
3. An LLM-discovered, human-readable search strategy finds them more efficiently than generic search, transfers to unseen data, and costs nothing per audit after discovery.

## Run plan
1. Implement state API, sandbox, evaluator, programs database; F0 with mock LLM.
2. Dev evolution with GBCloud deepseek-v4-flash (one in-flight request; ~300 samples, est. 2-3 h).
3. Selection, freeze, then test runs (CPU only).
4. Optional: repeat evolution with a stronger LLM once the pipeline is final.
