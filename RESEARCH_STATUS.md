# Research status — 2026-12-14

## Q1 (active)
Can adaptive LLM weight-space programming discover more functionally distinct, near-optimal models than strong numerical search, thereby revealing model-choice instability that finite conventional searches miss?

## Scope
- Start with small, already-trained MLPs; regression first. Classification/anomaly detection and XAI are subsequent tasks, DML optional only with justified use case.
- Fix reference f0, model class F, predictive distribution P, loss L, tolerance epsilon, audit distribution Q and behavior map T before evaluation.
- Permit arbitrary weight modification within F subject to predictive-loss feasibility. No weight-distance or activation-specific constraint as a scientific requirement. Computational budgets are comparison controls.
- LLM generates candidate modification programs; mathematical information is guidance, not a mandatory family. Evaluate functions, not weight vectors.
- Model-choice stability is distinct from adversarial/input robustness.

| Claim | Status | Evidence |
|---|---|---|
| C1: a valid discovered subset underestimates true diameter and overestimates inverse-diameter stability | testing; derived, independent review pending | T1 |
| C2: same-distribution MSE diameter can be uninformative about structural variation | testing; derived under conditions | T2 |
| C3: cross-distribution audits can expose otherwise hidden behavior differences | testing | T3, E11, E12 |
| C4: LLM weight modification covers more distinct feasible mechanisms than non-LLM search with the same edit DSL, repair and budget (RD2) | proposed; primary | E13 exploratory only; R15 design |
| C5: proposed index improves a practically meaningful audit decision | proposed | no validated application yet |

## Immediate next action
R15 step 1b: tune gradient comparators on dev seeds disjoint from evaluation (accept only if head-only variant recovers >= 95% of head oracle), add repair-only ablation and exact-head row, then re-run with a new locked protocol. Step 1 results: research/R15_STEP1_RESULTS.md (DSL-vs-gradient void). LLM pilot waits for an adequate comparator; R14 runner import and G0 can proceed in parallel.

## Blockers
No code or raw experiment artifact has been imported in this initial documentation commit. Prior R08B–R13 numbers were reported in the preceding research conversation but not independently reproduced here. API calls have not been verified; no confirmed LLM superiority, novelty, or manuscript acceptance claim. Compare official DIVERSE/Dropout implementations and related literature before submission.
