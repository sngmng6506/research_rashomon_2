"""Shape-level edit DSL for NAMs, shared repair, and the 4-layer edit record.

Record layers: program (what was executed), intent (proposer's declared mechanism;
None for non-LLM proposers), effect (measured by code), verification (computed by
code). Human-readable summaries are generated from measured effect only.
"""
import numpy as np
from . import nam

OPS = {
    "scale_shape": {"feature": ("feature",), "factor": ("float", -2.0, 2.0)},
    "flatten": {"feature": ("feature",)},
    "flip": {"feature": ("feature",)},
    "smooth": {"feature": ("feature",), "factor": ("float", 0.0, 1.0)},
    "sharpen": {"feature": ("feature",), "factor": ("float", 1.0, 3.0)},
    "perturb_shape": {"feature": ("feature",), "sigma": ("float", 0.0, 1.0)},
    "reinit_unit": {"feature": ("feature",), "unit": ("unit",)},
    "zero_unit": {"feature": ("feature",), "unit": ("unit",)},
    "set_unit_activation": {"feature": ("feature",), "unit": ("unit",), "act": ("choice", nam.ACTS)},
    "set_feature_activation": {"feature": ("feature",), "act": ("choice", nam.ACTS)},
    "scale_unit_input": {"feature": ("feature",), "unit": ("unit",), "factor": ("float", -3.0, 3.0)},
    "shift_unit": {"feature": ("feature",), "unit": ("unit",), "delta": ("float", -2.0, 2.0)},
    "scale_unit_output": {"feature": ("feature",), "unit": ("unit",), "factor": ("float", -3.0, 3.0)},
    "shift_bias": {"delta": ("float", -2.0, 2.0)},
    "shift_input": {"feature": ("feature",), "delta": ("float", -2.0, 2.0)},
}
IDENTITY = {"factor": {"scale_shape": 1.0, "smooth": 1.0, "sharpen": 1.0, "scale_unit_input": 1.0,
                       "scale_unit_output": 1.0},
            "sigma": 0.0, "delta": 0.0}
MECHANISM = {"scale_shape": "rescale", "flatten": "suppress", "flip": "sign_flip",
             "smooth": "reshape", "sharpen": "reshape", "perturb_shape": "perturb",
             "reinit_unit": "perturb", "zero_unit": "suppress",
             "set_unit_activation": "activation", "set_feature_activation": "activation",
             "scale_unit_input": "reshape", "shift_unit": "reshape",
             "scale_unit_output": "rescale", "shift_bias": "offset", "shift_input": "reshape"}
MAX_LEN = 3


class InvalidProgram(ValueError):
    pass


def validate(prog, d, h):
    if not isinstance(prog, list) or not 1 <= len(prog) <= MAX_LEN:
        raise InvalidProgram(f"program must be a list of 1..{MAX_LEN} commands")
    for c in prog:
        if not isinstance(c, dict) or c.get("op") not in OPS:
            raise InvalidProgram(f"unknown op in {c!r}")
        spec = OPS[c["op"]]
        if set(c) - {"op"} != set(spec):
            raise InvalidProgram(f"wrong arguments for {c['op']}")
        for k, s in spec.items():
            v = c[k]
            if s[0] == "choice":
                if v not in s[1]:
                    raise InvalidProgram(f"{c['op']}.{k}={v!r} not in {s[1]}")
            elif s[0] in ("feature", "unit"):
                hi = d if s[0] == "feature" else h
                if not isinstance(v, (int, np.integer)) or isinstance(v, bool) or not 0 <= v < hi:
                    raise InvalidProgram(f"{c['op']}.{k}={v!r} out of range")
            elif not isinstance(v, (int, float)) or isinstance(v, bool) or not s[1] <= v <= s[2]:
                raise InvalidProgram(f"{c['op']}.{k}={v!r} out of range")


def touched(prog):
    return sorted({c["feature"] for c in prog if "feature" in c})


def apply(p, prog, seed):
    """Deterministic given seed (perturb/reinit draw from it), so edits replay."""
    q = nam.copy(p)
    d, h = q["W"].shape
    validate(prog, d, h)
    rng = np.random.default_rng(seed)
    for c in prog:
        op, j = c["op"], c.get("feature")
        if op == "scale_shape":
            q["V"][j] *= c["factor"]
        elif op == "flatten":
            q["V"][j] = 0.0
        elif op == "flip":
            q["V"][j] *= -1.0
        elif op in ("smooth", "sharpen"):
            q["W"][j] *= c["factor"]
            q["C"][j] *= c["factor"]
        elif op == "perturb_shape":
            for k in ("W", "C"):
                q[k][j] += c["sigma"] * (np.std(q[k][j]) + 1e-8) * rng.normal(size=h)
        elif op == "reinit_unit":
            u = c["unit"]
            q["W"][j, u], q["C"][j, u] = rng.normal(), rng.normal()
        elif op == "zero_unit":
            q["V"][j, c["unit"]] = 0.0
        elif op == "set_unit_activation":
            q["A"][j, c["unit"]] = nam.ACTS.index(c["act"])
        elif op == "set_feature_activation":
            q["A"][j] = nam.ACTS.index(c["act"])
        elif op == "scale_unit_input":
            q["W"][j, c["unit"]] *= c["factor"]
        elif op == "shift_unit":
            q["C"][j, c["unit"]] += c["delta"]
        elif op == "scale_unit_output":
            q["V"][j, c["unit"]] *= c["factor"]
        elif op == "shift_bias":
            q["b"] = float(q["b"] + c["delta"])
        elif op == "shift_input":              # g_j(x) -> g_j(x - delta): curve moves right by delta
            q["C"][j] = q["C"][j] - q["W"][j] * c["delta"]
    return q


def random_program(rng, d, h):
    prog = []
    for _ in range(rng.integers(1, MAX_LEN + 1)):
        op = list(OPS)[rng.integers(len(OPS))]
        c = {"op": op}
        for k, s in OPS[op].items():
            if s[0] == "feature":
                c[k] = int(rng.integers(d))
            elif s[0] == "unit":
                c[k] = int(rng.integers(h))
            elif s[0] == "choice":
                c[k] = s[1][rng.integers(len(s[1]))]
            else:
                c[k] = float(rng.uniform(s[1], s[2]))
        prog.append(c)
    return prog


def repair(p, X, y, a, frozen, steps, lr):
    """Shared repair. Edited features (frozen) keep their subnets. Other features'
    output weights and the bias are refit exactly by least squares; then `steps`
    Adam steps on the non-frozen subnets only. Cost in passes = steps + 1."""
    d, h = p["W"].shape
    free = np.array([j not in frozen for j in range(d)])
    H = nam.hidden(p, X, a)
    fixed = np.einsum("ndh,dh->n", H[:, ~free, :], p["V"][~free]) if (~free).any() else 0.0
    Phi = np.concatenate([H[:, free, :].reshape(len(X), -1), np.ones((len(X), 1))], axis=1)
    G = Phi.T @ Phi + 1e-8 * len(X) * np.eye(Phi.shape[1])
    sol = np.linalg.solve(G, Phi.T @ (y - fixed))
    p["V"][free] = sol[:-1].reshape(free.sum(), h)
    p["b"] = float(sol[-1])
    if steps:
        nam.train(p, X, y, a, steps, lr=lr, mask=free.astype(float))
    return steps + 1


def measure(parent, edited, repaired, f0_concl, X, y, a, L0):
    """Effect layer: performance gap, importance shares before/after repair, flips."""
    out = {}
    I_par, I_edit, I_rep = (nam.importance(m, X, a) for m in (parent, edited, repaired))
    tot = I_par.sum() + 1e-12
    out["eps_after_edit"] = nam.mse(edited, X, y, a) / L0 - 1
    out["eps"] = nam.mse(repaired, X, y, a) / L0 - 1
    d_edit, d_total = (I_edit - I_par) / tot, (I_rep - I_par) / tot
    out["importance_delta"] = d_total.round(4).tolist()
    rep_part = np.abs(d_total - d_edit).sum()
    out["repair_share"] = float(rep_part / (np.abs(d_edit).sum() + rep_part + 1e-12))
    s = nam.direction(repaired, X, a)
    out["flips"] = [nam.key(c) for c in f0_concl if not nam.holds(c, I_rep, s)]
    order = np.argsort(d_total)
    out["reliance_from"] = [int(j) for j in order[:2] if d_total[j] < -0.01]
    out["absorbed_by"] = [int(j) for j in order[::-1][:2] if d_total[j] > 0.01]
    return out


def summary(prog, eff, names):
    """Template summary from measured effect (never from proposer text)."""
    dl = np.array(eff["importance_delta"])
    src, dst = int(np.argmin(dl)), int(np.argmax(dl))
    ops = ", ".join(f"{MECHANISM[c['op']]}({names[c['feature']] if 'feature' in c else 'bias'})" for c in prog)
    flips = ", ".join(eff["flips"]) if eff["flips"] else "none"
    return (f"{ops}; loss +{100 * eff['eps']:.2f}%; reliance {names[src]} {dl[src]:+.2f} -> "
            f"{names[dst]} {dl[dst]:+.2f}; flipped: {flips}; repair share {eff['repair_share']:.2f}")


def minimize(prog, seed, parent, target, f0_concl, ctx):
    """Verification layer: shortest/weakest program that still flips `target` and
    stays feasible. Greedy command removal, then halve continuous params toward
    identity. Returns (program, passes_used)."""
    used = 0

    def ok(pr):
        nonlocal used
        try:
            e = apply(parent, pr, seed)
        except InvalidProgram:
            return False
        if ctx.cfg.get("repair_mode") != "none":
            used += ctx.repair_cost
            repair(e, ctx.Xs, ctx.ys, ctx.act, touched(pr), ctx.cfg["repair_steps"], ctx.cfg["repair_lr"])
        used += 1
        if nam.mse(e, ctx.Xs, ctx.ys, ctx.act) > ctx.cap:
            return False
        I, s = nam.importance(e, ctx.Xs, ctx.act), nam.direction(e, ctx.Xs, ctx.act)
        return not nam.holds(target, I, s)

    cur = list(prog)
    changed = True
    while changed and len(cur) > 1:
        changed = False
        for i in range(len(cur)):
            trial = cur[:i] + cur[i + 1:]
            if ok(trial):
                cur, changed = trial, True
                break
    for i, c in enumerate(cur):
        for k in ("factor", "sigma", "delta"):
            if k in c:
                ident = IDENTITY[k] if k != "factor" else IDENTITY["factor"].get(c["op"], 1.0)
                for _ in range(4):
                    v = 0.5 * (c[k] + ident)
                    trial = [dict(x) for x in cur]
                    trial[i][k] = float(v)
                    if ok(trial):
                        cur = trial
                        c = cur[i]
                    else:
                        break
    return cur, used
