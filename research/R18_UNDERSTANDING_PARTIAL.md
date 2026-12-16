# R18 understanding test — partial (4 of 6 pairs)

Protocol protocol/r18_understanding.json (per-edit LLM deepseek-v4-flash, RD5 no repair, RD6 pass/fail + flips feedback, budget 200 passes; arms differ only in model view). Stopped by the GBCloud daily quota after 4 complete pairs (tanh/relu × seeds 50, 51); the pre-registered decision needs 6 pairs, so no verdict yet. A first launch was aborted because invalid programs were free (results/r18_understanding_aborted_free_invalid).

| pair | intent match (sym − weights) | target flip | pass rate | conclusions broken (test) | test score |
|---|---|---|---|---|---|
| tanh s50 | +0.009 | +0.009 | +0.07 | 0 (2 vs 2) | +0.020 |
| relu s50 | +0.020 | +0.020 | +0.34 | +1 | +0.019 |
| tanh s51 | +0.095 | +0.085 | −0.13 | +2 | +0.120 |
| relu s51 | −0.010 | −0.020 | +0.53 | +1 | +0.091 |
| mean | +0.029 (3/4 >0) | +0.024 | +0.20 | +1.0 (3/4 >0, 1 tie) | +0.062 (4/4 >0) |

Means per arm: test score weights 0.038, symbolic 0.100, random walk (same budget, no LLM) 0.103.

Reading (provisional)
- Direction is consistent: with the symbolic view the LLM breaks more conclusions on test (4/4 pairs higher score) and its edits pass the epsilon test more often (3/4).
- Absolute intent match stays very low in both arms (0-9.5% of proposals): the LLM rarely flips the conclusion it targets.
- The symbolic view brings the per-edit LLM from far below the random walk (weights view 0.038) to its level (0.100 vs 0.103), not above it.
- Remaining 2 pairs (seed 52) to be run when quota allows; verdict per the locked rule after that.
