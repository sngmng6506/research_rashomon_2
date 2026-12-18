# Paper skeleton (HKUSTDial Supervisor-Skills / tech-paper-template), 2026-12-18

Input: README, RESEARCH_STATUS, RESEARCH_DECISION (RD1-RD11), RESEARCH_LOG, research/IDEA_EVAL_2026-12-18.md. R21-R25 result documents are not in this repository, so any claim resting on them is marked "unverified here". Status: planning document, not a claim.

## 1. Paper-type positioning
- Type: New Problem/Setting. The contribution is the audit target eps*(C), the smallest validation-loss increase that flips a conclusion C of a deployed model, measured data-free during search and verified once on test.
- Rationale: the LLM planner was matched or beaten by the random walk (R16-R23), so it cannot carry a Technique narrative; the metric and the setting are what survive.

## 2. Thinking template

| Stage | Content |
|---|---|
| Research background | Deployed tabular models (NAM, linear) are explained through conclusions (importance top1/order, direction, shape location, decision). Many near-equal-loss models exist (Rashomon set), so a conclusion that holds for f0 may flip at negligible cost. |
| Limitation 1 | Rashomon-set methods report set-level summaries (MCR/VIC importance ranges, fixed-eps consensus, Laberge et al.; XHack top-k at fixed eps), not the minimal loss cost to flip one stated conclusion. |
| Limitation 2 | Explanation-manipulation and recourse-multiplicity work fine-tune on data or test counterfactual survival; they do not audit a conclusion with a deployed model, its preprocessing and no training signal. |
| Limitation 3 | Standard exploration (retraining, dropout) misses most conclusion counterexamples (NAM2); gradient search needs data and a differentiable surrogate. |
| Key Idea / Our Goal | Define and estimate eps*(C) per conclusion type with weight-only edits found by a planner, so a reader gets a certified "this conclusion breaks at cost eps*" number plus a readable edit record. |
| Challenge 1 | Feasibility without fitting: edits must stay inside the eps-set with no repair and no labels during search (RD5, RD9). |
| Challenge 2 | Search is hard without data: pure weight-edit random search found 1.5-1.7 of 9.8 flippable conclusions vs 8.8 with repair (RD5 dev check). |
| Challenge 3 | Attribution: any planner gain may come from hints, loss feedback, feature names or the shift_input op rather than the LLM (IDEA_EVAL MAJOR 1). |
| Methodology topic sentence | A class-adapter audit: conclusion types and model classes are separate modules; a planner proposes edits, a judge certifies feasibility, test verifies once. |
| Module A (Challenge 1) | Label-free judges: sup-norm certificate L(f) <= (sqrt(L0)+Delta)^2 plus prior judge rms_{x~N(0,I)}|f-f0| with conservative and stationary thresholds (RD9, RD10); final verification on test. |
| Module B (Challenge 2) | Edit DSL with direct compensation ops (scale_unit_output, shift_bias, shift_input) and a planner given weights-only symbolic views under the N(0,1) prior (RD7, RD8). |
| Module C (Challenge 3) | Equal-information comparison: analytic planner with the same hints, CMA-ES at equal budget, gradient and exact-head references, names masked, >= 20 targets x 3 reps on pre-registered held-out seeds. |
| Contribution 1 | Formal definition of eps*(C) per conclusion type and the exact reference on linear/NAM head class (Sec. 3). |
| Contribution 2 | Data-free audit protocol: label-free judges and one-shot test verification (Sec. 4). |
| Contribution 3 | Planner and equal-information baselines showing what, if anything, the LLM adds (Sec. 5-6). Wording must follow the outcome of Module C. |

## 3. Self-consistency checks
- Check 1 Limitations -> Key Idea: pass. Each limitation (no per-conclusion cost, data dependence, weak exploration) is answered by eps*(C), the data-free protocol and the edit search.
- Check 2 Key Idea -> Challenges: pass. Feasibility, hard data-free search and attribution follow from "estimate eps* without data using a planner".
- Check 3 Challenges -> Methodology: pass on structure (A, B, C map one-to-one). Open: Module C is a design, not yet executed.
- Check 4 Methodology -> Contributions: partial. Contribution 3 promises more than is currently evidenced; it holds only if Module C favours the planner, else it becomes a negative or "random walk is the strong baseline" result (RESEARCH_STATUS option a).

## 4. Severity summary
- 0 CRITICAL, 2 MAJOR, 2 MINOR.
- MAJOR: (1) Contribution 3 has no confirming evidence in this repository; the earlier LLM-beats-blind-search claim is data-refuted (R16-R23) and must not headline. (2) Novelty against Zhong et al. (NeurIPS 2023), Laberge et al., XHack, RashomonLLM, PluralCBM is argued by differing axes only; the literature check is unverified here.
- MINOR: (1) threshold-location conclusions need a bootstrap tolerance. (2) R21-R25 artifacts and R24 numbers are not imported, so every number above that comes from them is unreproduced.
- Top three fixes first:
  1. Run Module C (equal-information baselines, pre-registered seeds) before writing any LLM claim.
  2. Import the R21-R25 protocols and results and log R24 in RESEARCH_LOG.
  3. Fix scope to NAM + linear exact on 4-6 public tabular datasets; move label-free MLP and steering to future work.

## 5. Next suggested skill
Checks 3 and 4 are not clean, so do not run `intro-drafter` yet. After Module C results exist, re-run this skeleton, then `intro-drafter`; run `deep-research` on the Limitation 1-2 citations before any related-work text.
