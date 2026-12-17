# Research decisions

## RD1 — Establish separate research track (2026-12-14)
User-approved direction: find diverse functions satisfying the predictive-loss constraint and propose a stability/robustness index based on their functional diversity. LLM-WSP is the discovery mechanism, not the objective. This supersedes the narrower proposals to optimize local Jacobian directions, first-order cancellation or ReLU activation-boundary crossings. Keep those results as mathematical evidence, not hard constraints.

## RD2 — LLM weight modification is the discovery method (2026-12-14)
User decision: diverse near-optimal models are discovered by LLM-proposed weight modifications. C4 stays a central claim and is tested, not assumed. Primary LLM hypothesis is archive coverage (number of mutually distinct feasible mechanisms at equal evaluation budget), not diameter alone. Decisive control: identical edit DSL and repair with a non-LLM quality-diversity proposer. Design: research/R15_LLM_WSP_DESIGN.md.

## RD3 — Rashomon set on the same data; performance criterion and observable separated (2026-12-14)
User clarification: the goal is to construct, from an already trained f0, the set of models whose performance on the same data is within epsilon of f0, using LLM weight-space programming. Performance improvement is not a goal.
- Set-defining criterion M (same data, held-out check): predictive performance (MSE/accuracy) first, then anomaly-detection performance (AUROC). R = {f : M(f) >= M(f0) - epsilon} (or loss <= loss(f0) + epsilon).
- Observables T measured within the set: per-sample predictions / anomaly-score ranking, XAI feature importance, model-implied effects (change of output under intervention on a feature; not identified causal effects).
- Q-shift diameter (RD1/R15) becomes a secondary analysis, not the primary target. Q-aware gradient search becomes a reference, not a primary comparator.
- Method argument to test: LLM/DSL search needs only evaluations of M, so non-differentiable criteria (AUROC) can define the set directly; gradient methods need a surrogate.
- Order: (1) regression MSE x feature importance, (2) anomaly AUROC x score ranking and importance, (3) model-implied effect ranges.
Interpretation recorded by Claude: feature importance and causal relations are observables, not set-defining constraints; revise if the user intends otherwise.

## RD4 — FunSearch: the LLM discovers search strategies offline (2026-12-15)
Per-edit LLM proposals matched Random/QD on count, cost per run and hit provider limits, but showed structural signal. Decision: use the LLM FunSearch-style to evolve a proposer function (strategy) over the fixed NAM2 skeleton; frozen strategies are evaluated without an LLM against Random/QD, tuned gradient and a hand heuristic on unseen seeds and benchmarks. Per-edit LLM proposer kept as an expensive reference. Design: research/R16_FUNSEARCH_DESIGN.md.

## RD5 — No repair; data is read, never fitted; final scoring on test only (2026-12-15)
User decision: candidate models are produced by weight edits alone. No repair or any other fitting of weights to data during search (repair counted as cheating). Data roles: train = f0 training only; search split = read-only feedback during exploration (feasibility, conclusion status); test split = final scoring only, never seen by the search or the strategy. Conclusions and eps of the final report are computed on test. The NAM2 head refit of f0 on train and set_split=train are dropped.
Comparators: same-condition (no fitting) = Random-DSL, QD-DSL, hand heuristic; data-fitting methods (repair-DSL, targeted gradient, retraining) are references only.
Dev check (seeds 99-101, nonlinear, 6000 passes): without repair Random finds 1.5 and QD 1.7 of 9.8 flippable conclusions vs 8.8 with repair — repair did most of the work; pure weight-edit search is hard, leaving room for a strategy. DSL gains direct compensation ops scale_unit_output and shift_bias.

## RD6 — Strategy information boundary: data only as a pass/fail test (2026-12-15)
User decision: data serves only to test candidates. The strategy sees model weights (f0 and archive members), the list of f0 conclusions to audit, the DSL, and for each tried candidate only the test outcome: passed the performance (epsilon) test or not, and which conclusions it flips (Rashomon counterexample test). No data statistics (correlations, importance values, loss values) are exposed to the strategy or the LLM. Evolution scoring and final scoring are computed by the evaluator (search split during evolution, test split at the end).

## RD7 — Symbolic view for the LLM, model unchanged (2026-12-16)
User decision: give the LLM weights-only symbolic summaries of each shape function (expression fitted to g_j on a fixed input grid, no data) to raise its understanding; edits still act on the original NAM weights and activations (structure unchanged). Symbolic model editing (changing the model class) rejected because it alters the original model. First test: per-edit LLM, weights view vs symbolic view, intent-match rate as the understanding measure (protocol/r18_understanding.json).

## RD8 — Input prior for weights-only views (2026-12-17)
The input region cannot be derived from weights alone (tested: active-unit hull, divergence at the data edge). Weights-only views use the model's preprocessing as part of the model: inputs are standardized with training statistics, and summaries assume x_j ~ N(0, 1) (same principle as data-free methods that rely on statistics stored in the model, e.g. DeepInversion, data-free quantization). Check on 8 models: prior variance of g_j vs data importance, rank correlation 0.979 (fixed-range amplitude 0.921; active-unit hull 0.214). The fixed [-3, 3] grid used so far was a convention resting on the same assumption.

## RD9 — Class-adapter framework; label-free search verified on test (2026-12-17)
Paper setting: the auditor has the trained model, its preprocessing and a labeled test set that must not drive the search. Search uses no labels: a candidate passes if a certificate bounds its loss increase by epsilon, using sup_{x in box} |f(x) - f0(x)| <= Delta and L(f) <= (sqrt(L0) + Delta)^2, where L0 comes from model metadata (training loss; smaller L0 makes the test stricter, so the bound stays sound). Conclusions during search are computed under the RD8 prior; final conclusions, losses and flips are verified once on test. Common modules (edit loop, judges, strategies, verification) are class-independent; each model class supplies an adapter: edit operations, certificate, prior conclusions, symbolic view. Classes: linear/GLM (exact, reference), additive GAM/NAM (exact 1-D certificates, main), small MLPs (sound but loose bounds, extension), tree ensembles (later).

## RD10 — Positioning and why an LLM (2026-12-17)
User decision: position the work as a data-free audit, not as better counterexample search in general.
- Counterfactual explanations (Wachter 2017) change inputs of a fixed model; recourse-under-multiplicity work (Pawelczyk 2020, Upadhyay 2021, Black 2021, Hamman 2023) tests whether counterfactuals survive model change. Neither audits explanation conclusions over the Rashomon set.
- Explanation manipulation (Heo 2019 NeurIPS, arXiv 1902.02041; Dombrowski 2019; Slack 2020) fine-tunes weights on training data to change explanations at a small accuracy cost. This is our targeted_grad + repair baseline, which was strongest when data are available (NAM2: 13.0 of 13.3). It is the mandatory upper-bound baseline with data and is not applicable without data.
- Claim domain: the auditor holds a deployed model and its preprocessing, searches without labels, and verifies once on a labeled test set; output is the counterexample plus a readable edit record.
Hypotheses for using an LLM (performance alone is not the reason), each with the regime where it should and should not win:
- H2 coordinated edits: counterexamples that need several features changed together (correlated features absorbing each other's effect) are rare for a random walk; the LLM, reading symbolic views, proposes them. Predict: targeted-query advantage on correlated benchmarks (triple), none on independent ones (linear).
- H4 no data: without labels or with few search samples there is no data-derived direction, so prior knowledge is the only guidance. Predict: LLM advantage grows as search data shrinks; tie when search data are plentiful.
- H3 semantics: with meaningful feature names on real data the LLM finds counterexamples a domain expert finds plausible. Needs a real dataset; synthetic names showed no effect (LLM_G1_DEV).
If all fail, the remaining LLM role is writing a reusable search strategy once (FunSearch transfer gain, R16/R17).
Label-free judges after the R20 pilot (certified worst case is sound but admits ~2% of the eps budget): add a prior judge on rms_{x~N(0,I)}|f - f0| with two thresholds, conservative Minkowski sqrt(L0)(sqrt(1+eps)-1) and stationary-f0 sqrt(eps L0) (assumes residuals orthogonal to the edit); test precision tells which assumption holds.

## RD11 — Conclusion-type audit, independent of model class (2026-12-17)
User decision: the framework is a Rashomon robustness audit per conclusion type, not an audit of one XAI model family. Conclusion types are modules separate from model-class adapters (wsp/conclusions.py): importance (top1, order), direction (sign), shape (monotone, threshold location, interior optimum location) and decision (prediction vs a declared threshold at declared operating points). Each type emits only conclusions that hold for f0 with a declared margin (fixes prior-vs-test disagreement near ties). Types use two adapter primitives: the effect curve of a feature (NAM exact, linear exact, default partial dependence over the prior or data, so MLPs need no new conclusion code) and predict. Causal language is restricted to model-implied effects. NAM stays the main class because its effect curves are exact, so a flip reflects the model, not explainer noise; MLPs get the same conclusions through partial dependence. Interactions and anomaly-detection conclusions are deferred to the MLP stage.

## Definitions
Let F be the declared hypothesis class (initially all realizable functions of a fixed MLP architecture), f0 a pretrained reference, and P the predictive distribution.

R_epsilon^P(f0) = { f in F : L_P(f) <= L_P(f0) + epsilon }.

The reference need not be optimal. Do not change architectures or loss caps across methods without declaring a different experiment. For a prespecified observable T and distance d_Q:

D_T(epsilon) = sup_{f,g in R_epsilon^P} d_Q(T(f),T(g)).
R_T(epsilon) = s / (s + D_T(epsilon)), for a fixed s > 0.

For prediction use T(f)=f, d_Q(f,g)=sqrt(E_Q[(f(X)-g(X))^2]); s may be a fixed predictive scale such as training-label standard deviation (nonzero). For XAI use a prespecified explanation functional and meaningful distance, not arbitrary post-hoc choice. Q must reflect a declared audit question; decorrelation is a stress test, not automatically a causal or realistic shift.

Report diameter itself and the full D(epsilon) curve; inverse-diameter index is a candidate monotone transformation, not by itself a novelty claim. Optional integrated index over a fixed epsilon interval is secondary. A single extreme pair suffices for diameter, so distinguish diameter discovery from coverage of the full set. Do not call average pairwise distance a guaranteed lower bound on full-set average.

## Method
Same pretrained model and budget per method. Compare Vanilla WSP, evidence-guided WSP, frozen R13 program, covariance rerouting, full-weight constrained gradient, exact head where feasible, and stronger numerical/official Rashomon comparators. The agent may generate programs using covariance, residuals, architecture, finite changes, prior candidates and failures. Preserve candidate loss feasibility and archive diversity; evaluate on independently held-out data. Report compute/API/token usage and all invalid proposals.

## Falsification
If frozen numerical search achieves comparable discovery under comparable budgets, no independent LLM advantage is established. If audit-distribution dependence makes the metric scientifically uninformative, narrow the claim rather than selecting favorable Q after results. Novelty must exceed existing model reliance, predictive multiplicity and Rashomon exploration work. A discovery of instability is not certification of stability.
