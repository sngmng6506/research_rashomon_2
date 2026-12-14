# R15 — LLM weight-space programming as a Rashomon-set discovery method

Status: design, not executed. Supersedes the method framing of R14; R14 remains the API/connectivity pilot. Protocol values marked LOCK must be fixed and hashed before any held-out result is inspected.

## RD2 decision this design implements
The user fixed the discovery mechanism: diverse near-optimal models are found by an LLM that proposes weight modifications to a trained model. The research question is therefore no longer "is there a stability index" alone but "under what conditions does LLM-proposed weight modification find Rashomon-set members that numerical search does not". The design must be able to answer "no".

## Why an LLM could plausibly win (hypotheses, not claims)
Maximum pairwise distance (diameter) needs only one extreme pair; a tuned constrained gradient with restarts is likely to find it. The LLM's plausible advantage is elsewhere:

- H1 Mode coverage. Numerical searches started from f0 tend to return near-duplicates of a few modes. An LLM proposes qualitatively different structural edits (reroute a correlated feature group, swap neuron roles, cancel a pathway and repair), so its archive may contain more mutually distinct mechanisms at an equal evaluation budget.
- H2 Q-free discovery. Disagreement-based methods (DivDis, D-BAT) need samples from the target distribution Q. An LLM can use P-side structure (feature correlation, architecture, feature descriptions) to propose diversity without Q samples; Q is used only for final audit.
- H3 Readable mechanisms. Each discovered model carries the edit program that produced it, giving an audit report of the form "an equally accurate model relies on x2 instead of x1".

H1 is the primary test. H2 and H3 are secondary and are only claimed if H1 or a matched-budget alternative shows the LLM contributes.

## Primary metric: archive coverage, with diameter reported
Fix a behavior map T and distance d (LOCK). Two behaviors are used:

- T_pred(f) = predictions on a fixed audit sample from Q; d = RMS difference (as in RD1).
- T_rel(f) = feature-reliance vector on P (e.g. normalized permutation or squared-gradient importance, LOCK the exact estimator); d = L1 or rank distance. This descriptor is Q-free and connects to Model Class Reliance.

Coverage: the delta-packing number N_delta(A) = size of the largest subset of the feasible archive A whose members are pairwise at least delta apart under d (greedy approximation, same algorithm for all methods). Report the curve over a LOCKed delta grid, plus diameter D (RD1) and the T1 caveat: all quantities are lower bounds on the true set.

Feasibility: a candidate counts only if L(f) <= L(f0) + epsilon on the search split, and the final archive is re-checked on an untouched validation split. Candidates failing validation are reported as invalid, never silently dropped.

## Search loop
Archive-based, proposal-evaluate-repair:

1. Context given to the LLM (P-side only, never held-out data): architecture and weight summaries, feature correlation structure on P, optional feature descriptions, archive summary (T_rel descriptors of current members, per-member edit programs), last-round outcomes including infeasible proposals.
2. The LLM returns K edit programs in a bounded DSL (below), each with a one-line stated intent.
3. Each program is applied to a chosen archive member, then a fixed repair operator projects the result back toward feasibility.
4. Accept into the archive if feasible; novelty against the archive is logged but does not gate acceptance (no test-driven selection).

### Edit DSL (bounded, no arbitrary code execution)
Primitives (LOCK the final list and parameter ranges): scale/zero/negate a neuron's in- or out-weights; copy or swap neurons; first-layer reroute A <- A + t (A u) v^T (T6); add a scaled direction between two input columns; change one hidden unit's activation within the declared class (only if F declares mixed activations; otherwise excluded); refit output layer.

### Repair operator (shared by all methods)
Fixed procedure, e.g. exact least-squares head refit on the search split, followed by at most R steps of gradient descent on L_P only (no diversity term). Same R for every method. Repair is a declared part of every method so the comparison isolates the proposer.

## Comparators (equal number of candidate evaluations including repair)
The key control is the same DSL and repair with a non-LLM proposer:

| Method | Proposer | Purpose |
|---|---|---|
| LLM-WSP | LLM, full context | method under test |
| LLM-WSP-masked | LLM, feature names and descriptions removed | separates semantic knowledge from structure reading |
| LLM-WSP-blind | LLM, no archive/feedback | separates adaptivity from prior |
| Random-DSL | uniform over DSL | floor |
| QD-DSL | MAP-Elites / novelty search over DSL, descriptor T_rel | strongest non-LLM proposer with identical action space |
| Frozen R13 | fixed program | prior hand-authored heuristic |
| Pair-gradient | joint (f,g) augmented Lagrangian, multi-restart, maximizes d | strongest continuous diameter search |
| Diversity-gradient | K-member ensemble, diversity penalty on T_rel or T_pred(Q) | continuous coverage search |
| DivDis / D-BAT style | uses unlabeled Q | Q-aware upper reference for H2 |
| Dropout Rashomon | dropout masks | existing Rashomon exploration |
| Exact head / T3 oracle | analytic, where feasible | ground truth in linear settings |

Report compute per method: candidate evaluations, gradient steps, wall-clock, LLM calls and tokens.

## Benchmarks
1. Linear feature space with correlated groups: T3 gives exact D_PQ; MCR range gives exact reliance range. Measures recovery fraction.
2. Nonlinear redundancy: several features carry the same latent signal through different nonlinear maps.
3. No-redundancy control: coverage should stay small for every method; a method that reports large coverage here is flagged.
4. One or two public tabular datasets with a declared natural shift (e.g. temporal split) for Q.

Models: small trained MLPs, regression first; ReLU, Tanh, GELU, SiLU.

## Gates (thresholds LOCKed before running)
- G0 Pipeline: R14 ping and self-test pass; responses and failures archived without secrets.
- G1 Feasibility: post-repair feasibility of LLM proposals at least a LOCKed fraction; otherwise fix DSL/repair before any comparison.
- G2 LLM value (H1): LLM-WSP coverage exceeds both QD-DSL and Diversity-gradient on at least a LOCKed share of paired seeds with paired intervals above zero, in benchmarks 2 and 4.
- G3 Attribution: LLM-WSP minus LLM-WSP-blind and minus LLM-WSP-masked reported; interpret, do not gate.
- Kill: if QD-DSL matches LLM-WSP within the LOCKed margin, the LLM claim is dropped; the surviving contribution is DSL+repair quality-diversity search, recorded as a negative result for C4.

## Run order
1. Local, no API: implement DSL, repair, Random-DSL, QD-DSL, gradient comparators, benchmarks 1-3. Check oracle recovery in benchmark 1. This also sizes the budget.
2. G0/G1 with the LLM on 4 models (R14 scale).
3. Paired-seed comparison (LOCK seed count, at least 10 per setting) on benchmarks 2-4.
4. Independent review before promoting any claim.

## Open items for the user
- Supply or import the R14 runner (wsp_r14_gbcloud.zip) so its command format can be merged into the DSL.
- Choose the public dataset(s) for benchmark 4 and the declared Q.
- Confirm LLM (gpt-oss-120b) and a second LLM for robustness.
