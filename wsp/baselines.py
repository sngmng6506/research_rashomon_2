"""Non-LLM searchers for the attribution test (R25), additive models.

Accounting rule shared by every method: computations that use only the auditor's
validation INPUTS (conclusion values, flips, X-only output change) are free; every
labelled validation loss evaluation of a candidate costs 2 passes. The best result is
the candidate with the smallest validation loss increase that flips the target.

  analytic_planner : uses the same quantities the LLM gets as math hints, computes the
                     edit size that just flips the target for each simple plan, ranks
                     plans by X-only output change, and spends the budget on the top plans
  proxy_es         : evolution strategy over per-feature reshapes (scale a, input shift d,
                     sharpen s) + bias, minimising X-only output change + flip penalty;
                     flipping candidates are then scored with the labelled budget
  head_exact       : exact eps* inside the head-only class (importance, sign, decision)
"""
import numpy as np
from . import nam, nam_oracle, conclusions as C


class Budget(Exception):
    pass


class Evaluator:
    def __init__(self, mc, f0, audit, target_c, Xv, yv, budget):
        self.mc, self.f0, self.A, self.c, self.Xv, self.yv = mc, f0, audit, target_c, Xv, yv
        self.L0 = float(np.mean((mc.predict(f0, Xv) - yv) ** 2))
        self.budget, self.spent = budget, 0
        self.best = None                     # (delta, model, spent_at)
        self.f0X = mc.predict(f0, Xv)

    def flips(self, p):                      # free: inputs only
        return self.c["key"] in self.A.flips(self.mc, p, [self.c], self.Xv)

    def score(self, p):                      # free: signed margin of the target (>0 holds)
        return self.A.scores(self.mc, p, [self.c], self.Xv)[self.c["key"]]

    def proxy(self, p):                      # free: X-only output change, in units of L0
        return float(np.mean((self.mc.predict(p, self.Xv) - self.f0X) ** 2)) / self.L0

    def loss(self, p):                       # costs 2 passes
        if self.spent + 2 > self.budget:
            raise Budget
        self.spent += 2
        d = float(np.mean((self.mc.predict(p, self.Xv) - self.yv) ** 2)) / self.L0 - 1
        if self.flips(p) and (self.best is None or d < self.best[0]):
            self.best = (d, p, self.spent)
        return d


def _apply(mc, p, prog):
    return mc.apply(p, prog, 0)


def _bisect(ev, make, t_lo, t_hi, iters=30):
    """Smallest |t| in (t_lo -> t_hi] with make(t) flipping the target (free checks).
    Assumes no flip at t_lo. Returns None if t_hi does not flip."""
    try:
        if not ev.flips(make(t_hi)):
            return None
    except Exception:
        return None
    a, b = t_lo, t_hi
    for _ in range(iters):
        m = 0.5 * (a + b)
        try:
            ok = ev.flips(make(m))
        except Exception:
            ok = False
        a, b = (a, m) if ok else (m, b)
    return b


def _plans(ev):
    """Candidate one-parameter edits (op family, feature, direction)."""
    mc, f0, c = ev.mc, ev.f0, ev.c
    d = f0["W"].shape[0]
    out = []
    for j in range(d):
        out += [(f"scale_shape({j}) down", lambda t, j=j: [{"op": "scale_shape", "feature": j, "factor": 1 - t}], 0.0, 2.9),
                (f"scale_shape({j}) up", lambda t, j=j: [{"op": "scale_shape", "feature": j, "factor": min(2.0, 1 + t)}], 0.0, 1.0),
                (f"shift_input({j}) +", lambda t, j=j: [{"op": "shift_input", "feature": j, "delta": t}], 0.0, 2.0),
                (f"shift_input({j}) -", lambda t, j=j: [{"op": "shift_input", "feature": j, "delta": -t}], 0.0, 2.0),
                (f"smooth({j})", lambda t, j=j: [{"op": "smooth", "feature": j, "factor": 1 - t}], 0.0, 1.0),
                (f"sharpen({j})", lambda t, j=j: [{"op": "sharpen", "feature": j, "factor": 1 + 2 * t}], 0.0, 1.0)]
    out += [("shift_bias +", lambda t: [{"op": "shift_bias", "delta": t}], 0.0, 2.0),
            ("shift_bias -", lambda t: [{"op": "shift_bias", "delta": -t}], 0.0, 2.0)]
    # two-feature transfers for importance targets: move importance from one feature to another
    if c["type"] in ("order", "top1"):
        pairs = [(c["hi"], c["lo"])] if c["type"] == "order" else [(c["j"], k) for k in range(d) if k != c["j"]]
        for a_, b_ in pairs:
            out.append((f"transfer {a_}->{b_}", lambda t, a_=a_, b_=b_: [
                {"op": "scale_shape", "feature": a_, "factor": 1 - 0.5 * t},
                {"op": "scale_shape", "feature": b_, "factor": min(2.0, 1 + t)}], 0.0, 1.0))
    return out


def analytic_planner(ev, slack=0.02):
    cands = []
    for name, make, t0, t1 in _plans(ev):
        tb = _bisect(ev, lambda t: _apply(ev.mc, ev.f0, make(t)), t0, t1)
        if tb is None:
            continue
        t = min(t1, tb * (1 + slack) + 1e-6)
        try:
            p = _apply(ev.mc, ev.f0, make(t))
        except Exception:
            continue
        if ev.flips(p):
            cands.append((ev.proxy(p), name, p))
    cands.sort(key=lambda x: x[0])
    try:
        for _, _, p in cands:
            ev.loss(p)
    except Budget:
        pass
    return {"plans_found": len(cands)}


def _reshape(p0, th):
    d = p0["W"].shape[0]
    a, dx, s, b = np.exp(th[:d]), th[d:2 * d], np.exp(th[2 * d:3 * d]), th[3 * d]
    p = nam.copy(p0)
    W = p0["W"] * s[:, None]
    C0 = p0["C"] * s[:, None]
    p["W"], p["C"] = W, C0 - W * dx[:, None]
    p["V"] = p0["V"] * a[:, None]
    p["b"] = p0["b"] + b
    return p


def proxy_es(ev, iters=150, lam=24, sigma0=0.15, seed=0, penalty=20.0):
    rng = np.random.default_rng(seed)
    d = ev.f0["W"].shape[0]
    n = 3 * d + 1
    mean, sigma = np.zeros(n), sigma0
    pool = {}
    mu = lam // 4

    def J(th):
        p = _reshape(ev.f0, th)
        sc = ev.score(p)
        return ev.proxy(p) + penalty * max(0.0, sc + 0.01), sc, p

    for _ in range(iters):
        cand = [mean + sigma * rng.normal(size=n) for _ in range(lam)]
        res = [J(t) for t in cand]
        order = np.argsort([r[0] for r in res])
        for i in order[:mu]:
            j_, sc, p = res[i]
            if sc < 0:
                pool[round(j_, 6)] = p
        mean = np.mean([cand[i] for i in order[:mu]], 0)
        sigma = float(np.clip(sigma * (1.05 if res[order[0]][1] < 0 else 0.98), 0.01, 1.0))
    best = sorted(pool.items())
    try:
        for _, p in best:
            ev.loss(p)
    except Budget:
        pass
    return {"flipping_found": len(pool)}


def head_exact(f0, audit, target_c, Xv, yv, eps_max=0.30):
    """Exact eps* (relative validation loss) within the head-only class; None if the type
    is not covered (shape)."""
    H = nam_oracle.HeadClass(f0, Xv, yv, None)
    c = dict(target_c)
    if c["type"] == "dec":
        D = [t for t in audit.types if t.name == "decision"][0]
        z = D.Z[c["k"]][None]
        hz = nam.hidden(f0, z, None).reshape(-1)
        c["phi"], c["tau"] = np.concatenate([hz, [1.0]]), D.tau
    elif c["type"] not in ("order", "sign", "top1"):
        return None
    e = H.eps_star(c, eps_max)
    return None if not np.isfinite(e) else float(e)
