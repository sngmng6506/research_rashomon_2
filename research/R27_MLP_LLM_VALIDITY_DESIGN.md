# R27 design: does the LLM add value on MLPs? (primary LLM-validity test)

Status: design, not run, not locked. Written 2026-12-18. Lock by adding protocol/r27_mlp.json and its sha256 before the first LLM call. NAM (closed form), linear (exact) and other classes stay in the paper as separate experiments (RD9, RD11); the claim that the LLM matters is tested here first, because NAM hints give a non-LLM planner the answer in closed form.

## Why MLP
- NAM: edit effects on importance, location and decision are exact (math_hints.OP_EFFECTS), so a same-information planner can compute the edit directly; R25 tests exactly this, and a null there is expected for importance/direction.
- MLP: features interact, so no closed form per edit. Any hint is numeric (sensitivity computed on validation inputs). This is the regime where RD10 predicts an LLM advantage (H2 coordinated edits, multi-op programs). It is also where the LLM can fail honestly.

## Existing evidence (R24, development only)
results/r24_agent/results.json: 4 usable targets on NAM, 1 run per arm. math <= sym where anyone broke on test (5.6 vs 9.0, 16.1 vs none, 8.4 vs 10.9, test %). At 36 passes the random walk found the flip in 1 of 20 runs; LLM math 3 of 4. No same-information planner was compared. R25 results are not in this repository, so no per-conclusion-type breakdown of R25 exists; R27 must record the type per target from the start.

## What exists / what is missing in the code
- wsp/mlp.py: one-hidden-layer numpy MLP with analytic gradients (W1, b1, w2, b2), activations.
- core.ModelClass already provides default conclusions (top1, order, sign) and partial-dependence component() for non-additive classes; conclusions.py provides shape and decision types on top of component/predict.
- Missing: an MLPClass adapter (ops, small_ops, apply, sup_diff, importance, direction, describe), the UA-DSL (below; NAM adapter gets it too), numeric math hints for MLPs, and an MLP benchmark registry. G0 below tests these before any LLM call.

## Setting (fixed before running)
- Models: one hidden layer, H = 32, tanh (ReLU as a second activation on dev only), d = 6, benchmarks nonlinear, triple, linear-with-interaction (new: y includes x_i*x_j), control; same generators, n_per_split 2000, f0 trained on train only (f0_steps 6000, lr 0.01). Fresh seeds 500-505 for test models; dev seeds 99-101 for calibration only.
- Data roles RD5/RD6: search split read for validation loss and conclusions; test split only for the one final check; no data statistics shown to proposer beyond per-candidate pass/fail, validation loss increase and flips. Computations on validation inputs without labels are free; each labelled validation loss evaluation costs 2 passes (as R25). Budget 36 passes.
- Conclusions (RD11): importance top1/order via permutation or partial-dependence variance, direction sign via PD slope, shape (thr/peak/mono, bootstrap tolerance fixed from R24 finding), decision at 10 prior points; each with a declared margin. Targets: all conclusions holding for f0 with margin, stratified sample of >= 30 targets across >= 6 models.
- Objective per target: smallest validation loss increase that flips it, cap +30%, verified once on test.

## Unified action space (UA-DSL; replaces the NAM-specific 15-op DSL for R27 onward)
Why: the 15 NAM ops (wsp/nam_dsl.py) overlap (flatten = scale_shape 0, flip = scale_shape -1, zero_unit ~ scale_unit_output 0, sharpen/smooth = scale_unit_input on all units of a feature) and include undirected noise ops (perturb_shape, reinit_unit, set_*_activation). The op list must not depend on the model class, otherwise a NAM vs MLP difference cannot be attributed to class structure (RD9: common modules are class-independent).

Common view: f(x) = b0 + sum_u v_u * act_u(w_u . x + c_u). NAM = every unit has w_u supported on one feature; MLP = dense w_u (one hidden layer first; deeper nets later through the same unit selector). Units are addressed by a selector U: a list of unit ids, "all", or "feature:j" (units of feature j; NAM exact, MLP = units whose |w_uj| share of ||w_u|| is largest for j, fixed rule recorded in the lock file).

| Op | Effect | Subsumes (old DSL) |
|---|---|---|
| scale_out(U, a), a in [-3, 3] | v_u *= a | scale_shape, flatten (a=0), flip (a=-1), zero_unit, scale_unit_output |
| scale_in(U, j, a), a in [-3, 3]; j = "all" allowed | w_uj *= a (j=all: pre-activation scaling, w_u and c_u *= a, centres stay put) | scale_unit_input, sharpen, smooth |
| shift_in(U, j, d), d in [-2, 2] | curve moves along feature j: c_u -= w_uj * d | shift_input |
| shift_unit(U, d), d in [-2, 2] | c_u += d | shift_unit |
| shift_bias(d), d in [-2, 2] | b0 += d | shift_bias |
Ablation only (not in the primary arm): swap_act(U, act). Dropped as undirected: perturb_shape, reinit_unit. Five directed ops, each a closed-form change of the parameters; deterministic, so a planner or CMA-ES uses the identical ops and parameter ranges. Random-walk small ranges are scaled from these ranges once, in the lock file.

Program = ordered list of 1..L commands. L is a pre-registered variable: primary L = 3 (as before, for continuity), ablation L in {1, 5}; L = 1 isolates single-op sufficiency, L > 1 allows coordinated edits (H2). Invalid program (unknown op, out-of-range, bad selector) costs 1 pass. No repair, no fitting.

Size: the discrete choice per command is op (5) x selector x feature, roughly 5 x (2 + d + H) x d for an MLP; reported in the lock file so that search-space size is the same number for LLM and non-LLM arms. NAM and MLP use the same ops and ranges, so class effects can be separated.

Soundness: sup_diff upper bound per unit via Lipschitz constants of act (LIP table in wsp/classes.py), exactly as for NAM; the ops change only (v_u, w_u, c_u, b0), so |v' a(w'x+c') - v a(w x+c)| is bounded unit-wise.

Decision (2026-12-18, user): R27 and the main experiments fix the action space to UA-DSL for every arm. Free-form direct weight editing (LLM writes parameter/value lists) versus a defined action space is a separate later experiment (llm_free vs llm_ua; non-LLM arms in raw weight space), not part of R27.

Continuity: results from R16-R25 used the old DSL and stay labelled "old DSL". Because UA-DSL subsumes the useful old ops, one extra check is to re-run R24/R25 NAM targets with UA-DSL (non-LLM arms only, no tokens) to confirm that the reduction does not lose reachable flips (target: UA-DSL planner flips >= the old-DSL planner on the same targets).

## Arms (all at 36 labelled passes unless noted)
| Arm | Information / access | Purpose |
|---|---|---|
| llm_nohint | weights summary: unit table plus PD curves under N(0,1) prior | baseline LLM |
| llm_sym | + symbolic view of PD curves | RD7 |
| llm_pd | + PD hint (wsp/pd_hints.py): current margin, PD curves of the relevant features, probe-response table (one small UA-DSL edit -> change of margin, first-order estimate of the edit reaching margin 0, prior-rms cost proxy); validation inputs only, no labels | R25 analogue, same form for every class |
| planner_numeric | same probe table (pd_hints.probe_table), deterministic: try the best in-range probe estimates, refine by line search on the free margin, verify the best by labelled loss | decisive non-LLM control, identical information |
| margin_descent | label-free gradient or finite-difference descent on target margin with prior-judge penalty (free computations), top candidates verified by loss | strong generic control |
| proxy_es | CMA-ES over op parameters with the same cost accounting | R25 control |
| rw36, rw400 | random walk (reference for earlier runs) | continuity |
| grad_labelled | targeted gradient with labels | reference upper bound, data used (RD10), not a comparator |
LLM arms: Opus-tier sub-agent (context-free, one target per agent, <= 5 parallel), 3 calls x 6 proposals, 3 reps per target. Names masked (x0..x5) in all arms; a named arm only on real-data stage.
Note planner_numeric and margin_descent use free validation-input computations, so the sensitivity hint is not exclusive to the LLM; the LLM must beat them to justify itself.

## Stratification for H2 (pre-registered)
Single-op sufficiency: a target is "single-op" if planner_numeric flips it using one op family; otherwise "coordinated". Prediction (RD10 H2): LLM advantage concentrated on coordinated targets; none on single-op. Report both strata and per conclusion type.

## Primary test and decision rule (stated before running)
Per target with >= 1 equal-budget method flipping it: LLM (llm_pd, best of its reps by pre-fixed rule: median of 3) wins if its validation eps is lower than the best of planner_numeric, margin_descent and median proxy_es (no flip = cap). One-sided sign test over informative targets, targets clustered by model (report cluster-robust or per-model results). Decision (2026-12-18, user): hints are PD-based for every class so classes are comparable; the NAM closed-form hint (math_hints, exact) stays a separate arm (llm_closed / planner exact) to test whether exactness removes the LLM's value. PD hides pairwise interactions; an ICE or interaction summary is optional and, if added, goes to the planner too.
- LLM advantage on MLP: wins >= 70% of informative targets, sign test p < 0.05, and effect also on test-verified eps. Then run R26 (haiku 5.5 robustness) before any general claim.
- No LLM advantage: wins <= 50%. Paper headline = eps*(C) measurement plus numeric planners; LLM role reduced to readable edit records or one-time FunSearch strategy; record as negative result.
- Strata mismatch (win only on coordinated): report as scoped claim (H2), not general.
- Otherwise inconclusive: add models (seeds 506+) before deciding.

## Gates before spending LLM tokens
- G0 adapter tests: UA-DSL ops reproduce the old NAM ops they subsume (flatten, flip, shift_input, sharpen) to numerical precision; apply/copy correctness, sup_diff soundness (random inputs never exceed it), importance/direction equal an independent numeric implementation, f0 conclusions hold, finite-difference sensitivities match analytic gradients.
- G1 calibration on dev seeds 99-101: set eps/cap and benchmark difficulty so planner_numeric solves 30-70% of targets (avoid floor/ceiling); no test split touched.
- G2 run all non-LLM arms first and store their outputs; only then run LLM arms. Prompts and hint text hashed into the lock file. Resumable runner: skip saved target-arm-rep; never rerun a completed one.
- G3 smoke run with 2 targets per benchmark, 1 rep, to count tokens and cost; set the token budget before the full run.

## Cost control
Per LLM arm: 30 targets x 3 reps x 3 calls = 270 calls; two LLM arms plus nohint = about 800 calls. Non-LLM arms use no tokens and run in parallel processes. R26 (haiku 5.5) reuses the stored non-LLM outputs and only adds LLM arms.

## Risks
- Free validation-input sensitivities may let planner_numeric match the LLM; that is the answer, not a failure of the design.
- PD-based conclusions are approximate: use margins and report noise-floor flips separately (check on a duplicate model refit).
- Small number of models: avoid pooling targets as independent; report per-model.
- Shape conclusions: bootstrap tolerance required (R24: thr flips on validation did not carry to test).
- Opus vs haiku: do not mix model tiers inside one decision rule.

## Next
1. Implement UA-DSL (wsp/ua_dsl.py), MLPClass, numeric hints and registry in wsp/ (G0 tests in tests/).
2. G1 calibration, then lock protocol/r27_mlp.json.
3. Run non-LLM arms; then smoke LLM run; then full.
