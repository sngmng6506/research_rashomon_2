# Prior work map (searched 2026-12-14)

Scope: Rashomon-set construction for neural networks, conclusions/explanations over Rashomon sets, robustness-over-Rashomon definitions, LLM weight-space programming. Search-based; read originals before citing in a manuscript. Absence below means "not found in this search", not proof of absence.

## A. Rashomon-set exploration for neural networks (method competitors)
| Work | What it does | Relation |
|---|---|---|
| Hsu & Calmon, Rashomon Capacity, NeurIPS 2022 | AWP: adversarial weight perturbation of a pretrained model per sample/class under loss constraint | gradient, per-sample; baseline |
| Hsu et al., Dropout-based Rashomon set exploration, ICLR 2024 (code: jpmorganchase/dropout-rashomon-set-exploration) | dropout masks on a trained net; theory linking dropout rate to loss deviation; also re-training and AWP implementations | official baseline code |
| Eerlings et al., DIVERSE, arXiv 2601.20627 (Jan 2026) | frozen pretrained net + FiLM latent z, CMA-ES (gradient-free) with disagreement fitness, accept within eps of validation accuracy; predictive-multiplicity metrics only, no explanations; retraining most diverse, DIVERSE far cheaper | **closest method**: starts from trained reference, gradient-free, non-differentiable acceptance. Our "non-differentiable criterion" advantage is NOT unique to LLM-WSP |
| Ciaperoni et al., rule-set Rashomon exploration; TreeFARMS (Xin et al.); GAM Rashomon ellipsoids (Zhong et al.) | exact/approximate sets for interpretable classes | not NN; oracles for small classes |

## B. Explanations / conclusions over the Rashomon set
| Work | Relation |
|---|---|
| Fisher, Rudin, Dominici, Model Class Reliance, JMLR 2019 | range of variable importance over the set; binary-search procedure; specific classes |
| Dong & Rudin, Variable Importance Clouds, 2020 | joint VI set over Rashomon set |
| Donnelly et al., Rashomon Importance Distribution, NeurIPS 2023 | VI distribution over Rashomon sets of bootstrap datasets; stability across data |
| Laberge et al., Partial Order in Chaos, JMLR 2023 | statements on feature attribution that hold for all models in the set -> partial orders; tractable classes (additive, kernel ridge, RF) | **closest to "robust conclusion" at fixed eps** |
| Explanatory multiplicity (NeurIPS 2022, "model indeterminacy"); SHAP explanation multiplicity (arXiv 2601.12654); EvoXplain (arXiv 2512.22240) | explanations differ across near-equal models; mostly via retraining | empirical motivation |
| Donnelly et al., UNIVERSE, AISTATS 2026 (PMLR v300) | VI with unobserved confounding over Rashomon sets | causal-side neighbor |
| Rashomon partitions for heterogeneity (arXiv 2404.02141); Parikh, anatomy of Rashomon effect (arXiv 2601.06730) | treatment-effect heterogeneity / partial identification as eps=0 Rashomon | causal framing; "model-implied effect" must not be called causal |

## C. Robustness defined over the Rashomon set
| Work | Relation |
|---|---|
| Hamman et al., robust counterfactuals under model multiplicity (ICML 2023; IEEE JSAIT 2024) | recourse valid under model change |
| ElliCE (Turbal, Voitsitska, Semenova), NeurIPS 2025 | counterfactuals provably valid over an ellipsoidal Rashomon approximation |
| Laberge et al. (above) | consensus at a fixed eps |
Not found: a conclusion-level "robustness radius" eps*(C) = sup eps at which all set members agree, estimated for neural networks by constructive counterexample search. Treat as candidate contribution pending deeper search (Rashomon curves, Semenova et al., may be adjacent).

## D. LLM weight-space programming and LLM+Rashomon
| Work | Relation |
|---|---|
| Takehi, Teoh, Zhang, Khattab, "Sparks of Weight-Space Programming", MIT CSAIL blog, 2 Nov 2026 | coined WSP; GPT-6 Astra reads/edits/writes weights; not peer-reviewed |
| "Weight-Space Programming Doesn't Need Transformers", arXiv 2611.22055 | follow-up |
| Salem, LLM editing of YOLO26 weights, arXiv 2611.17789 | **negative**: LLM hybrid vs matched random-policy hybrid not significant; replication AP change ~0 | supports our random/QD-DSL controls |
| RashomonLLM (arXiv 2607.09502); PluralCBM (arXiv 2612.03059) | LLMs build Rashomon sets of natural-language explanations / concept bottleneck models; no weight editing | LLM+Rashomon neighbors |
Not found: LLM-WSP used to construct Rashomon sets of a trained network.

## E. Anomaly detection
| Work | Relation |
|---|---|
| Explanation-driven AD ensembles (arXiv 2602.00208) | SHAP profiles to pick complementary detectors |
| Rashomon survival sets for predictive maintenance (arXiv 2502.15772) | Rashomon in industrial PdM |
Not found: Rashomon sets of anomaly detectors defined by AUROC with explanation/score-ranking multiplicity.

## Positioning consequences
1. Must compare to DIVERSE (gradient-free, reference-based), dropout and AWP with official code where possible; "non-differentiable criterion" is a shared property, not our novelty.
2. LLM value must beat a matched random/QD proposer (YOLO WSP study found no LLM advantage).
3. Conclusions over the set: cite MCR/VIC/RID/Laberge; our addition must be the eps-radius form + neural networks + constructive, readable counterexamples.
4. Candidate open niche: AUROC-defined Rashomon sets of neural anomaly detectors and robustness radii of their attribution/root-cause conclusions.
