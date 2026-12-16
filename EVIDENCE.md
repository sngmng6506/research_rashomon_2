# Evidence register

All entries below are handoff records. Derived results require independent review; prior numerical results are conversation-reported exploratory findings, not verified raw evidence in this repository. Preserve all unfavorable results.

## T1 — Monotone discovery bound
For a nonempty feasible archive A contained in R_epsilon, D_hat = diam(A) <= D*. With s > 0, R_hat = s/(s+D_hat) >= R* = s/(s+D*). For finite D*, difference = s(D*-D_hat)/[(s+D_hat)(s+D*)]. The inequality assumes actual feasibility in the declared population or exact empirical set. A held-out finite sample does not guarantee population feasibility. Adding feasible candidates cannot reduce archive diameter. A small diameter is insufficient evidence of true stability without upper bounds on missing functions.

## T2 — MSE same-distribution ceiling
For m(X)=E[Y|X], L_P(f)-L_P(m)=||f-m||_P^2. Hence D_P(epsilon) <= 2 sqrt(L_P(f0)-L_P(m)+epsilon). Equality when the class contains antipodal boundary points of this ball. In a sufficiently rich class the diameter then measures loss slack rather than structural differences. Do not assume f0=m. For fixed linear feature space, recenter at least squares optimum and use its own residual loss.

## T3 — Exact two-distribution linear oracle
For f_beta=beta^T phi(X), positive-definite G_P=E_P[phi phi^T] and G_Q=E_Q[phi phi^T], let r^2=L_P(f0)-L_P,min+epsilon (reference in fixed linear class). Then
D_PQ=2r sqrt(lambda_max(G_P^(-1/2) G_Q G_P^(-1/2))).
For r>0, D_P=2r. If G_P singular, unbounded diameter occurs when a null direction of G_P has positive G_Q norm and weights are unrestricted; otherwise restrict to quotient/range. Example: standardized two correlated features, true y=x1, Q independent, gives D_PQ/D_P=(1-rho)^(-1/2) for rho>=0. This is classical generalized eigenvalue geometry, not a novelty claim.

## T4 — Conditional feature-space obstruction
If all candidates factor through fixed A x, then predictions are invariant along ker(A). This applies to downstream modifications, not arbitrary input transformations. In one-dimensional bottleneck f=g(a^T x+b), normalized squared-gradient importance equals a_j^2/sum a_k^2 whenever total importance is positive. Fixing a prevents relative importance changes. Full-column-rank architectures do not have this kernel obstruction. A local Jacobian tangent-space limitation is not a global reachability result.

## T5 — Limits of local high-order search
If a C^2 finite-output map F has constant Jacobian rank near W and v is in ker(J), there is a local constant-F curve tangent to v. Differentiating twice yields H[v,v] in im(J). Thus exact first-order cancellation does not create a second-order component orthogonal to the full tangent space under these assumptions. Rank changes, activation transitions and finite nonlinear modifications are distinct cases.

## T6 — Architecture-agnostic rerouting
Modify first affine layer A to A+t(Au)v^T, giving f'(x)=f(x+t u(v^T x)) for the unchanged downstream network. If f is K-Lipschitz and u unit, E_P[(f'-f)^2] <= K^2 t^2 E_P[(v^T X)^2]. A low-variance direction can be cheaply modified in P yet matter in Q. Actual loss must be checked; no general guarantee of Q diversity.

## Prior experiments (reported, not independently checked)
| ID | Finding | Interpretation / limit |
|---|---|---|
| E08B | 36 bottleneck and 12 wide MLPs; at rho=.995 importance reversal in 8/12, below prespecified 9/12 | scoped bottleneck obstruction; not general MLP proof |
| E08C | 16 full-rank MLPs; local independent FiLM tangent residual averaged 38.42% in chosen directions; global bound certified 0/16 | local only; no official DIVERSE reproduction |
| E09 | 16 MLPs; high-order coupled search diameter .27865 vs additive .28066, 0/16 improved | negative result; do not claim higher-order advantage |
| E10 | 16 MLPs; near-null .09547, null .03832, random .27365 | fixed perturbation grid; no general null-space superiority |
| E11 | 24 MLPs, exact fixed head; rho=.995 audit Q search .76978 vs P search .31990; valid endpoints 6/8 | Q-specific stress test; finite evaluation |
| E12 | 16 MLPs, 4 activations; covariance 2.45622, full gradient 1.63603, head 1.25585, FiLM gradient .45710, random .31908, dropout .24671 | single high-correlation synthetic setting; simplified FiLM/dropout, not official reproduction |
| E13 | 4 fresh MLPs, one per activation; chat-LLM-authored two-round program 3.915625 vs covariance 2.286729, full gradient 1.722921, head 1.473998 | exploratory, four samples; same authored program can be frozen as deterministic baseline; no independent LLM attribution |
| E15 | R15 step 1 (36 jobs, locked protocol): Q-free DSL D_pred 1.06-1.92 vs Q-aware gradient 0.27-0.63; QD beats Random on reliance coverage (9/12, 11/12), not on D_pred; control passes | DSL-vs-gradient comparison void: gradient comparator below head-only oracle (inadequate); see research/R15_STEP1_RESULTS.md |
| E16 | Diagnostic, seed 99 (exploratory): pair gradient with mu=5-10, 1500 steps reaches D/s 4.9-10.2 vs locked mu=50 0.22-0.37 | search-split feasibility only; motivates step 1b tuning; suggests Q-aware gradient far exceeds Q-free DSL on Q-diameter |
| E17 | NAM1 (18 jobs, locked): DSL/targeted gradient flip ~16 conclusions vs retrain/dropout ~4-5 on nonlinear redundancy; QD = Random; no method below head-class bound | setup-dominated: f0 not optimal on D (repair-only lowers loss 6%, flips 28/352), repair share 0.6-0.9, half of conclusions trivial; see research/NAM1_RESULTS.md |
| E18 | NAM2 (18 jobs, fixed setup): nonlinear redundancy — DSL 12.5, tuned gradient 13.0, retrain 3.2, dropout 0.3 of 13.3 flippable conclusions; control 0; repair-only 0; gradient tighter eps (1.46 vs 1.82 x head bound); head-class bound almost never beaten; 42/149 records faithful | synthetic, small NAM, 3 seeds; no LLM; see research/NAM2_RESULTS.md |
| E19 | LLM G1 partial (sonnet-5.5, linear, 6 jobs, replayed): LLM found ≈ Random/QD/gradient (2.2 vs 2.0); feasible 43% vs ~21%; faithful record share 0.62 vs ~0.26; intent match 1.8% | stopped early for cost; n=6, linear only; see research/LLM_G1_PARTIAL.md |
| E20 | LLM dev pilot (deepseek-v4-flash, nonlinear, 6 jobs, 600 passes): found LLM 11.2 vs Random 12.2 / QD 11.5; feasible 56% vs 22%; lower eps than Random on 46/66 shared conclusions, even vs QD; faithful found 10.0 vs 8.8/7.7; named = masked; intent match 9-12% | n=6, dev pilot; see research/LLM_G1_DEV_RESULTS.md |
| E21 | R16 first FunSearch run (deepseek-v4-flash, 237 samples, no repair, pass/fail feedback only): frozen evolved strategy passes all locked gates — in-distribution test 0.146 vs QD 0.064 (19/20), hand 0.102 (14/20), random 0.089; transfer linear 0.246 vs QD 0.196, triple 0.153 vs 0.082; control 0.10 found | one run, stopped early by provider quota; absolute coverage ~3/13.5 conclusions; synthetic NAMs; see research/R16_RESULTS.md |
| E22 | R16 extended test (fresh seeds, 160 models): evolved beats QD 37/40, hand 37/40, random 33/40; F5 vs random walk FAILS by one win (27/40, +0.024 [0.002, 0.046]); random walk recovers ~75% of the gain; evolved breaks +0.68 conclusions/model more with half the passing candidates | single evolution run; synthetic NAMs; see research/R16_EXT_RESULTS.md |
| E23 | R17 (evolution seeded with random walk, 300 samples, fresh seeds 30-49): G2 FAILS (vs random walk in-dist 20/20, -0.008 [-0.025, 0.010]); transfer vs random walk +0.026 [0.016, 0.037] (R16 strategy +0.031 [0.018, 0.045]); both evolved strategies beat random/QD/hand everywhere | one LLM, synthetic NAMs; see research/R17_RESULTS.md |
| E24 | R18 understanding test, partial (4/6 pairs, quota): symbolic vs raw-weights view — test score +0.062 (4/4), conclusions broken +1.0, pass rate +0.20, intent match +0.029 (3/4) but absolute intent match 0-9.5%; symbolic per-edit LLM ≈ random walk (0.100 vs 0.103), weights view 0.038 | no verdict until 6 pairs; see research/R18_UNDERSTANDING_PARTIAL.md |
| E14 | R14 package previously prepared for GBCloud, offline checks reported; external call not verified | local execution pending, source import pending |

## Literature leads (verify originals, exact titles/years and protocols)
Structured map: research/LITERATURE.md (2026-12-14). Closest method: DIVERSE (arXiv 2601.20627). Closest conclusion-level work: Laberge et al. JMLR 2023. Negative LLM-WSP evidence: arXiv 2611.17789. FunSearch: Romera-Paredes et al., Nature 625:468-475 (2024), doi 10.1038/s41586-023-06924-6; AlphaEvolve: Novikov et al., arXiv 2506.13131.

Model Class Reliance (Fisher et al.), Predictive Multiplicity (Marx et al.), Dropout Rashomon, DIVERSE, weight-space programming. Added 2026-12-14, high overlap risk: Diversify and Disambiguate / DivDis (Lee, Yao, Finn), Agree to Disagree / D-BAT (Pagliardini et al.), Underspecification (D'Amour et al.), Rashomon Capacity (Hsu, Calmon). Quality-diversity search: MAP-Elites (Mouret, Clune), novelty search (Lehman, Stanley). LLM-as-optimizer / LLM-guided evolution: OPRO, FunSearch, Evolution through Large Models. Review existing Rashomon metrics, shift-aware ambiguity, and model uncertainty before claiming novelty. Do not infer novelty from this list.
