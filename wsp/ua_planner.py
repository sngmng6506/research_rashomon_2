"""Non-LLM controls on the UA-DSL (R27): planner_numeric and a random walk. Same ops, same cost accounting.

Accounting (as R25): computations on validation inputs without labels are free (margins, PD, probes);
each labelled validation-loss evaluation costs 2 passes. Result per target: smallest validation loss
increase among passing candidates that flip the target, or None.
"""
import json
import numpy as np
from . import core, pd_hints as H, ua_dsl


def _eval(mc, f0, judge, audit, c, X, q):
    """One labelled evaluation (2 passes). Returns (passed, flipped_target, loss_increase)."""
    ok = judge(f0, q)
    flipped = ok and c["key"] in audit.flips(mc, q, [c], X)
    return ok, bool(flipped), getattr(judge, "last", None)


def planner_numeric(mc, f0, judge, audit, c, X, budget=36, max_rows=24, bisect_iters=14):
    """Uses the same probe table as the LLM hint. For each probe row (smallest estimated edit first)
    a free bisection on the margin finds the edit value that reaches margin 0 inside the allowed
    range; the resulting single command is evaluated by the labelled judge (2 passes)."""
    m0, R, rows = H.probe_table(mc, audit, c, f0, f0, X)
    key, spent, best, tried = c["key"], 0, None, 0
    for r in rows[:max_rows]:
        if spent + 2 > budget:
            break
        arg = r["arg"]
        ident = H.PROBES[r["op"]][1]
        lo, hi = H.RANGES[arg]
        bound = hi if r["est"] > ident else lo
        def margin(v):
            q = mc.apply(f0, [H._cmd(r["op"], r["base"], v)], 0)
            return audit.scores(mc, q, [c], X)[key]
        if margin(bound) > 0:
            continue                                          # no sign change inside the range
        a, b = ident, bound                                   # margin(a) > 0 >= margin(b)
        for _ in range(bisect_iters):
            mid = 0.5 * (a + b)
            a, b = (mid, b) if margin(mid) > 0 else (a, mid)
        q = mc.apply(f0, [H._cmd(r["op"], r["base"], b)], 0)
        spent += 2
        tried += 1
        ok, flipped, eps = _eval(mc, f0, judge, audit, c, X, q)
        if ok and flipped and (best is None or eps < best["eps"]):
            best = {"eps": float(eps), "cmd": H._cmd(r["op"], r["base"], float(b))}
    return {"valid_eps": None if best is None else best["eps"], "best": best, "evals": tried, "passes": spent}


def proxy_es(mc, f0, judge, audit, c, X, budget=36, seed=0, n_free=200, n_struct=5, max_len=3):
    """Free-margin evolution strategy over UA-DSL programs of up to max_len commands (coordinated edits
    allowed). Objective (free: validation inputs, no labels): prior rms of the change plus a penalty while
    the target margin is > 0. (1+1)-ES with 1/5-rule step size per random structure; the best feasible
    points are then verified by the labelled judge (2 passes each)."""
    rng = np.random.default_rng(seed)
    key, d, n_units = c["key"], mc.n_features(f0), f0["W1"].shape[0]
    spec = mc.ops(f0)
    lo_hi = {"factor": H.RANGES["factor"], "delta": H.RANGES["delta"]}
    pool = []

    def structure():
        cmds = []
        for _ in range(int(rng.integers(1, max_len + 1))):
            op = list(spec)[int(rng.integers(len(spec)))]
            cmd = {"op": op}
            for arg, s in spec[op].items():
                if s[0] == "units":
                    r = int(rng.integers(3))
                    cmd[arg] = "all" if r == 0 else (f"feature:{int(rng.integers(d))}" if r == 1 else [int(rng.integers(n_units))])
                elif s[0] == "feature":
                    cmd[arg] = int(rng.integers(d))
                elif s[0] == "feature_or_all":
                    cmd[arg] = "all" if rng.random() < 0.25 else int(rng.integers(d))
            cmds.append(cmd)
        return cmds

    def build(cmds, theta):
        out = []
        for cmd, v in zip(cmds, theta):
            arg = H.PROBES[cmd["op"]][0]
            out.append({**cmd, arg: float(np.clip(v, *lo_hi[arg]))})
        return out

    def score(prog):
        try:
            q = mc.apply(f0, prog, 0)
        except core.InvalidProgram:
            return None
        m = audit.scores(mc, q, [c], X)[key]
        r = mc.prior_rms_diff(f0, q)
        return (r + 10.0 * max(m, 0.0) if np.isfinite(r) else None), m, r, prog

    per = max(1, n_free // n_struct)
    for _ in range(n_struct):
        cmds = structure()
        ident = np.array([H.PROBES[x["op"]][1] for x in cmds])
        rngs = np.array([lo_hi[H.PROBES[x["op"]][0]][1] for x in cmds])
        theta, sig = ident + 0.2 * rngs * rng.normal(size=len(cmds)), 0.15
        cur = score(build(cmds, theta))
        for _ in range(per):
            cand = theta + sig * rngs * rng.normal(size=len(cmds))
            s = score(build(cmds, cand))
            if s is None:
                continue
            if cur is None or s[0] < cur[0]:
                theta, cur, sig = cand, s, min(sig * 1.5, 0.5)
                if s[1] <= 0:
                    pool.append(s)
            else:
                sig = max(sig * 0.9, 0.01)
    feas = sorted({json.dumps(s[3], sort_keys=True): s for s in pool if s[1] <= 0}.values(), key=lambda s: s[2])
    best, spent = None, 0
    for s in feas:
        if spent + 2 > budget:
            break
        spent += 2
        q = mc.apply(f0, s[3], 0)
        ok, flipped, eps = _eval(mc, f0, judge, audit, c, X, q)
        if ok and flipped and (best is None or eps < best["eps"]):
            best = {"eps": float(eps), "cmd": s[3]}
    return {"valid_eps": None if best is None else best["eps"], "best": best, "passes": spent, "feasible": len(feas)}


def random_walk(mc, f0, judge, audit, c, X, budget, seed, max_len=2):
    """Near-identity UA-DSL edits on a random archive member; passing candidates join the archive (chaining)."""
    rng = np.random.default_rng(seed)
    small = mc.small_ops()
    d = mc.n_features(f0)
    n_units = f0["W1"].shape[0]
    arch, spent, best = [f0], 0, None
    while spent + 2 <= budget:
        parent = arch[int(rng.integers(len(arch)))]
        prog = []
        for _ in range(int(rng.integers(1, max_len + 1))):
            op = list(small)[int(rng.integers(len(small)))]
            name, lo, hi = small[op]
            cmd = {"op": op}
            for arg, spec in mc.ops(f0)[op].items():
                if spec[0] == "units":
                    r = rng.integers(3)
                    cmd[arg] = "all" if r == 0 else (f"feature:{int(rng.integers(d))}" if r == 1 else [int(rng.integers(n_units))])
                elif spec[0] == "feature":
                    cmd[arg] = int(rng.integers(d))
                elif spec[0] == "feature_or_all":
                    cmd[arg] = "all" if rng.random() < 0.25 else int(rng.integers(d))
            cmd[name] = float(rng.uniform(lo, hi))
            prog.append(cmd)
        try:
            q = mc.apply(parent, prog, 0)
        except core.InvalidProgram:
            spent += 1
            continue
        spent += 2
        ok, flipped, eps = _eval(mc, f0, judge, audit, c, X, q)
        if ok:
            arch.append(q)
            if flipped and (best is None or eps < best):
                best = float(eps)
    return {"valid_eps": best, "passes": spent}
