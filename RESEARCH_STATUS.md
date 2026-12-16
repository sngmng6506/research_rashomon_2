# Research status — 2026-12-14

## Q1 (active, RD3)
Given a trained model f0, can LLM weight-space programming construct the epsilon-Rashomon set on the same data (prediction or anomaly-detection performance) more completely than existing Rashomon exploration, as measured by the spread of predictions, feature importance and model-implied effects within the set? Q-shift diameter is secondary.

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
Choose framing after R17: (a) paper on conclusion robustness for weight-only Rashomon audits with the random walk as the strong baseline and LLM-evolved strategies as a transfer-gain finding (needs a pre-registered transfer test on fresh seeds); (b) change the regime where targeting should matter (larger models, budgets, or real data); (c) stronger LLM for evolution. See research/R17_RESULTS.md.

## Blockers
No code or raw experiment artifact has been imported in this initial documentation commit. Prior R08B–R13 numbers were reported in the preceding research conversation but not independently reproduced here. API calls have not been verified; no confirmed LLM superiority, novelty, or manuscript acceptance claim. Compare official DIVERSE/Dropout implementations and related literature before submission.
