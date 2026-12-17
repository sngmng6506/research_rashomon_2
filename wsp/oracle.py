"""Existence oracle for a target conclusion (uses data; an upper-bound reference, never
given to the audited methods).

Search family: per-feature affine reshaping of the NAM effect curves,
  g_j'(x) = a_j * g_j(b_j * (x - c_j)),  plus a bias shift,
realized exactly in NAM weights (W' = b W, C' = C - b W c, V' = a V). A (mu, lambda)
evolution strategy minimizes the target's signed score subject to search-split loss
<= (1 + eps) L0 (penalty). Success is then checked on test like any candidate.
A miss means "not reachable by affine reshaping within this budget", not non-existence.
"""
import numpy as np
from . import nam


def reshape(p0, theta):
    d = p0["W"].shape[0]
    a = np.exp(theta[:d]); b = np.exp(theta[d:2 * d]); c = theta[2 * d:3 * d]
    p = nam.copy(p0)
    p["W"] = p0["W"] * b[:, None]
    p["C"] = p0["C"] - p0["W"] * (b * c)[:, None]
    p["V"] = p0["V"] * a[:, None]
    p["b"] = p0["b"] + theta[3 * d]
    return p


def search(mc, f0, audit, target_c, Xs, ys, eps, evals=1500, seed=0, lam=24, sigma0=0.15):
    rng = np.random.default_rng(seed)
    d = f0["W"].shape[0]
    n = 3 * d + 1
    L0 = float(np.mean((mc.predict(f0, Xs) - ys) ** 2))
    cap = L0 * (1 + eps)

    def obj(theta):
        p = reshape(f0, theta)
        L = float(np.mean((mc.predict(p, Xs) - ys) ** 2))
        sc = audit.scores(mc, p, [target_c])[target_c["key"]]
        return sc + 10.0 * max(0.0, L / cap - 1), sc, L, p

    mean, sigma = np.zeros(n), sigma0
    best = None
    used = 0
    mu = lam // 4
    while used + lam <= evals:
        Z = rng.normal(size=(lam, n))
        cand = [mean + sigma * z for z in Z]
        res = [obj(t) for t in cand]
        used += lam
        order = np.argsort([r[0] for r in res])
        for i in order:
            o, sc, L, p = res[i]
            if L <= cap and sc < 0 and (best is None or sc < best[0]):
                best = (sc, p)
        mean = np.mean([cand[i] for i in order[:mu]], 0)
        succ = np.mean([res[i][0] < res[order[mu]][0] for i in range(lam)])
        sigma = float(np.clip(sigma * (1.1 if res[order[0]][0] < 0 else 0.97), 0.02, 1.0))
        if best is not None:
            break
    return {"found": best is not None, "evals": used, "model": None if best is None else best[1]}
