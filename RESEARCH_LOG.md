# Research log (append-only)

## 2026-12-14 — Initial handoff into research_rashomon_2
- RD1: User clarified the goal: satisfy a predictive loss constraint, discover maximally diverse functions, and derive a model-choice stability index. WSP is an exploration tool. Avoid restricting the approach to ReLU or a predetermined optimizer.
- T1–T6 retained as scoped derivations; E08B–E13 recorded as conversation-reported exploratory results. No independent replay or claim promotion performed.
- Key negative findings: R08B reversal frequency missed prespecified gate; R08C global bound failed; R09 high-order feedback did not improve diameter; R10 near-null search found less diversity than random at fixed perturbation scale. Keep these in the evidence register.
- R11 motivates separate predictive and audit distributions; R12 supplies strong architecture-agnostic covariance baseline; R13 chat-authored program motivates actual API pilot but does not isolate LLM benefit.
- R14 handoff: gpt-oss-120b using OpenAI-compatible GBCloud endpoint. Prior runner supplied separately as wsp_r14_gbcloud.zip, not yet imported here. Actual API connectivity and LLM runs not confirmed. Windows launch error concerned running from wrong directory and interpreter/dependency setup; do not interpret as API failure.
- Next: verify source, lock the protocol, run the actual API pilot and preserve raw records. No new experiments run during this repository initialization.

## 2026-12-14 — RD2 and R15 design
- User fixed LLM weight modification as the discovery method. Review raised three risks: (1) LLM value not yet separated from a frozen program, (2) DivDis/D-BAT/underspecification already target agree-on-P, disagree-on-Q, (3) E12 full-gradient baseline may be under-tuned (single endpoint at f0, no restarts).
- Response: primary LLM hypothesis moved from diameter to archive coverage (delta-packing number on prediction and feature-reliance descriptors); all methods share one DSL and repair; QD-DSL (MAP-Elites/novelty search) is the decisive non-LLM control; pair-gradient with restarts added. Kill criterion recorded. No experiment run.

## 2026-12-14 — R15 step 1 executed
- Implemented wsp/ (numpy MLP, DSL, shared repair, Random/QD-DSL, retrain, dropout, pair/ensemble gradient, T3 head oracle), tests 8/8, oracle recovery 94.8-98.7%.
- Pre-run change (recorded in protocol): common search margin eps 0.08 after out-of-protocol smoke run.
- Fixed before locking: gradient snapshot was taken after the optimizer step (recorded unchecked parameters).
- Result: DSL vs gradient comparison void because the locked gradient comparator was inadequate (below head oracle). QD improves reliance coverage over Random. Control passes. Next: step 1b comparator tuning on disjoint dev seeds, repair-only ablation.

## 2026-12-14 — RD3
- User: Rashomon set = similar performance on the same data (prediction, anomaly detection), observables include XAI importance and causal relations; built by LLM-WSP from a trained model. Recorded RD3; Q-shift moved to secondary; non-differentiable criteria (AUROC) identified as the method's testable advantage.

## 2026-12-14 — Literature map
- research/LITERATURE.md. DIVERSE already offers gradient-free, reference-based NN Rashomon exploration with accuracy tolerance; Laberge et al. cover consensus statements at fixed eps; robust counterfactuals cover recourse over the set; one YOLO WSP study found no LLM advantage over a random policy. Not found: LLM-WSP for Rashomon sets; eps-radius of conclusions for NNs; AUROC-defined Rashomon sets of anomaly detectors.

## 2026-12-14 — NAM1
- User: edit target = all weights and activation functions (not only output weights). Added per-unit activations and activation/weight DSL ops; head-only class kept only as exact eps* reference.
- Gradient comparator tuned on dev seed 99 before locking (mu=1, lr=0.01).
- Result recorded in research/NAM1_RESULTS.md: setup flaw (f0 not optimal on D) dominates; repair drives most changes; trivial conclusions. NAM2 protocol changes listed.

## 2026-12-14 — NAM2
- Applied NAM1 fixes; gradient re-tuned on dev seed under new setup. Control now clean, repair-only flips 0.
- Standard Rashomon exploration (retrain, dropout) misses most conclusion counterexamples; DSL edit search and tuned gradient find almost all head-flippable ones. LLM value on NAMs must be tested on faithfulness/readability, not count or eps.

## 2026-12-15 — LLM G1 pilot (stopped early)
- G0 passed (OpenRouter). Model switched by user to claude-sonnet-5.5 before results; prompt format fix after smoke run (seed 99). User stopped the run after 198 calls (USD 3.53) to save cost; plans to use the strong model once the pipeline is final. Added ReplayLLM for exact offline replay of logged responses.

## 2026-12-15 — LLM dev pilot (GBCloud deepseek-v4-flash)
- First launch blocked by GBCloud's one-concurrent-request policy; added global call lock and block-aware backoff; rescoped to nonlinear. 300 calls, 0 failures.
- LLM ≈ Random/QD on count, better feasibility and eps vs Random, names irrelevant, intent match low. Fixed method-level llm log_dir bug.

## 2026-12-15 — RD4 FunSearch design
- Chose FunSearch-style strategy discovery (R16) after per-edit LLM pilots. Design records skeleton, evolved function, evaluator score, programs database, sandbox, dev/selection/test splits, comparators and gates.

## 2026-12-15 — RD5
- User: repair is cheating (fits weights to data); final scoring only on test. Removed repair from the method, added direct compensation ops and repair_mode=none; dev check shows pure edit search is hard (Random 1.5 / QD 1.7 vs repair 8.8 of 9.8). R16 design amended (data roles, score without faithfulness term, comparators split by condition).

## 2026-12-15 — RD6 and R16 implementation
- RD6: strategy sees weights, conclusions, DSL and per-candidate pass/fail + flips only; data only as a test.
- Implemented wsp/strategy.py (sandboxed strategy execution: AST whitelist, restricted numpy proxy, child process with CPU/memory limits; skeleton without repair; State without data), HAND_HEURISTIC (weights-only, written before any test result), wsp/funsearch.py (islands, best-shot prompting, resets, overlapped evaluation), run_funsearch.py, tests/test_strategy.py. Mock evolution runs end to end (seed score 0.052 on evolution instances).
- R16 evolution run 1 stopped after 46 samples (kept as results/r16_evo_run1_rng_bug): 16/41 executed strategies crashed on every call because the RNG facade lacked numpy-Generator features (choice size/p, shuffle). Extended the facade and documented it in the prompt; 13/16 crashed programs run after the fix. Restarted evolution from scratch; no test data had been touched.

## 2026-12-15 — R16 results
- Evolution stopped at 237/300 (GBCloud daily quota). Fixed run_nam benchmark registry for 'triple' (appended; existing seeds unchanged) and reran the test; in-distribution numbers reproduced exactly.
- All locked gates F1-F4 pass. Evolved strategy = gentle paired rescaling + accumulation on accepted candidates + history reuse. See research/R16_RESULTS.md.

## 2026-12-15 — R16 extended test
- Random-walk control written and locked (gate F5) before running. Extended test on seeds 10-29: evolved replicates vs random/QD/hand; F5 fails by one win. Main gain = small-step chaining; residual targeting gain is positive but below the pre-registered threshold. Random-walk run on seeds 0-9 (protocol r16_test_rw) not run: superseded by the 40-model comparison.

## 2026-12-16 — R17
- Evolution from the random-walk seed (300 samples, no quota issues). Selection G1 pass; test G2 fails (kill rule: no in-distribution gain beyond chaining). Transfer benchmarks show a positive targeting gain for both evolved strategies over the random walk (reported, not gated). Test process died in a worker restart and was rerun from the saved selection.

## 2026-12-16 — RD7 / R18 understanding test
- Added wsp/symbolic.py (weights-only symbolic summaries), wsp/llm_view.py (per-edit LLM under RD5/RD6 with weights or symbolic view), run_understanding.py, quota-abort in the LLM client. Protocol locked before running.
- R18 understanding test first launch aborted: invalid programs were free in dsl_search, so an arm looped on over-long programs. Invalid programs now cost 1 pass; rerun all arms.
- R19 prepared (no LLM used): state.symbolic(i) for strategies, symbolic example in the FunSearch prompt, 12 evolution instances; protocols r19_evo/r19_test locked (test seeds 60-79). To run after the remaining R18 pairs when the GBCloud quota resets.

## 2026-12-18 - Supervisor-Skills installed
- Copied skills to .github/skills; ran tech-paper-template after idea-evaluator (research/TECH_PAPER_SKELETON_2026-12-18.md). Contribution 3 (LLM planner) is unsupported until the equal-information baseline test; R21-R25 artifacts are not in this repo.

## 2026-12-18 - R26/R27 designs
- R26 (haiku 5.5 model robustness of R25) and R27 (LLM validity on MLP, where no closed form exists; numeric non-LLM planners as decisive controls) designed, not run, not locked. R25 results are not in this repo, so no per-type breakdown yet; R24 (4 targets, NAM) is the only LLM-vs-random evidence. MLPClass, MLP DSL and numeric hints still to implement (wsp/mlp.py only has the numpy model).

## 2026-12-18 - Unified action space
- R27 design: replaced the class-specific 15-op NAM DSL by a class-independent UA-DSL (scale_out, scale_in, shift_in, shift_unit, shift_bias; swap_act ablation only) over a common unit view; program length L is a pre-registered variable (primary 3, ablation 1/5). Old-DSL results (R16-R25) stay labelled. Not implemented or locked.

## 2026-12-18 - UA-DSL implemented
- wsp/ua_dsl.py + tests/test_ua_dsl.py (8 tests pass): common unit view for NAM and MLP, 5 ops, selectors all/feature:j/ids, validation, random programs, search-space count. Reproduces the 11 old NAM ops it subsumes to 1e-12 (scale_in with feature=all scales w_u and c_u, so sharpen/smooth are exact). MLP selector feature:j = units with argmax|W_uj| = j (provisional). Not yet: MLPClass adapter (sup_diff, importance, describe), hints, benchmarks. Existing failures unrelated to this change: test_classes needs POSIX resource module (Windows), test_core oracle.head_diameter missing.

## 2026-12-18 - Action space fixed
- User: fix the defined action space (UA-DSL) for R27 and main experiments; defined vs free-form direct weight editing is a later experiment.

## 2026-12-18 - MLPClass adapter
- wsp/mlp_class.py (one hidden layer): UA-DSL apply, sound unit-wise sup_diff (tanh/relu/gelu/silu), PD-based importance/direction (RD11), describe (weights/symbolic). tests/test_mlp_class.py (7 tests): sup_diff soundness on random programs and corners, linear-limit importance/direction, independent PD check, flips, search loop. wsp/strategy.py: guarded the POSIX-only resource import so Rng/State and run_search work on Windows (sandboxed strategies still need fork); generic random walk and prompt op text handle the selector arg types. 29 tests pass (ua_dsl, mlp_class, nam, classes). Next: PD-based hints (proposed, pending decision), MLP benchmarks, G1 calibration.

## 2026-12-18 - PD hints
- wsp/pd_hints.py: class-independent hint for UA-DSL classes (margin, PD curves, probe-response table with first-order edit estimate and prior-rms cost proxy); same table feeds planner_numeric. tests/test_pd_hints.py (3 tests pass). R27 design: llm_math -> llm_pd; NAM closed-form hint kept as a separate arm. NAM adapter does not yet expose UA-DSL ops, so pd_hints works for MLPClass only so far.

## 2026-12-18 - R27 G1 calibration (dev seeds 99-101, no LLM, no test split)
- Added wsp/mlp_bench.py, wsp/ua_planner.py (planner_numeric on the shared probe table, UA-DSL random walk), benchmark 'interact', run_g1_mlp.py; MLPClass.component rewritten (fast exact PD, 0.09 s per score instead of 3 s).
- H=32 tanh, cap +30%, 36 passes, 4 benchmarks x 3 seeds x 5 targets = 60 targets. f0_steps 6000: planner solves 34/60 (57%), 7 of them with eps <= 0.5% (f0 overfit: train 0.079 vs search 0.135). f0_steps 1500: 31/60 (52%), 4 trivial, train 0.089 vs search 0.115. Choose 1500 (less overfit) for the lock.
- Unsolved by the planner (1500): sign 11/12, mono 9/12, dec 5/24, top1 3/3-ish, order 1/9; rw36 found nothing the planner missed (0 rw-only). Direction targets look unreachable with single ops inside the cap; coordinated (L=3) edits are where an LLM could add value (H2). Results: results/r27_g1_steps1500, results/r27_g1_steps6000.

## 2026-12-18 - R27 non-LLM arms and LLM smoke (haiku 5.5)
- protocol/r27_mlp.json (DRAFT, not locked), run_r27.py (targets/baselines/llm via sub-agents), wsp/ua_planner.py proxy_es (free-margin ES, up to 3 commands). Guarded POSIX-only fcntl import in wsp/llm.py. 30 targets on 6 MLPs (seeds 500/501), 720 baseline records in results/r27/baselines_s*.jsonl. Targets with any baseline flip: 20/30; planner_numeric 19, proxy_es (any of 3) 18, rw36 (any of 20) 11.
- Smoke, haiku 5.5 sub-agents, 2 targets x 3 rounds (results/r27_smoke): both flipped, valid eps 24.1% (order:2>4) and 23.7% (dec:7-) vs planner 12.6% / 9.5% and proxy_es median ~21-23% / mixed. Not evidence either way (n=2, one rep). Observation: in round 1 haiku used scale_out factor 1.5 and 2.0 while writing that it shrinks x2, i.e. it misread the multiplicative factor.
