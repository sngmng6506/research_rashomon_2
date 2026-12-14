"""Bounded weight-edit DSL and the shared repair operator.

A program is a list of commands (JSON objects). Every proposer (random, quality-
diversity, LLM) must emit this format; no arbitrary code is executed.
Out-of-range indices or parameters make the program invalid (never clipped
silently), so invalid LLM output is counted rather than repaired by us.
"""
import numpy as np
from . import mlp

OPS = {
    # op: {param: (kind, lo, hi)}; kind 'unit'|'feature' are index ranges filled at runtime
    "scale_out": {"unit": ("unit",), "factor": ("float", -2.0, 2.0)},
    "zero_unit": {"unit": ("unit",)},
    "negate_in": {"unit": ("unit",)},
    "swap_inputs": {"unit": ("unit",), "i": ("feature",), "j": ("feature",)},
    "move_feature": {"src": ("feature",), "dst": ("feature",), "t": ("float", 0.0, 1.0)},
    "scale_feature": {"feature": ("feature",), "factor": ("float", -2.0, 2.0)},
    "copy_unit": {"src": ("unit",), "dst": ("unit",)},
    "perturb_unit": {"unit": ("unit",), "sigma": ("float", 0.0, 1.0)},
    "reinit_unit": {"unit": ("unit",)},
}
MAX_LEN = 4


class InvalidProgram(ValueError):
    pass


def validate(prog, H, d):
    if not isinstance(prog, list) or not 1 <= len(prog) <= MAX_LEN:
        raise InvalidProgram(f"program must be a list of 1..{MAX_LEN} commands")
    for c in prog:
        if not isinstance(c, dict) or c.get("op") not in OPS:
            raise InvalidProgram(f"unknown op in {c!r}")
        spec = OPS[c["op"]]
        if set(c) - {"op"} != set(spec):
            raise InvalidProgram(f"wrong arguments for {c['op']}: {sorted(set(c) - {'op'})}")
        for k, s in spec.items():
            v = c[k]
            if s[0] in ("unit", "feature"):
                hi = H if s[0] == "unit" else d
                if not isinstance(v, (int, np.integer)) or isinstance(v, bool) or not 0 <= v < hi:
                    raise InvalidProgram(f"{c['op']}.{k}={v!r} out of range")
            else:
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not s[1] <= v <= s[2]:
                    raise InvalidProgram(f"{c['op']}.{k}={v!r} out of range")


def apply(p, prog, rng, activation):
    """Returns edited copy. rng is used only by perturb/reinit."""
    q = mlp.copy(p)
    H, d = q["W1"].shape
    validate(prog, H, d)
    for c in prog:
        op = c["op"]
        if op == "scale_out":
            q["w2"][c["unit"]] *= c["factor"]
        elif op == "zero_unit":
            q["w2"][c["unit"]] = 0.0
        elif op == "negate_in":
            q["W1"][c["unit"]] *= -1.0
            q["b1"][c["unit"]] *= -1.0
        elif op == "swap_inputs":
            h, i, j = c["unit"], c["i"], c["j"]
            q["W1"][h, i], q["W1"][h, j] = q["W1"][h, j], q["W1"][h, i]
        elif op == "move_feature":
            # rerouting (T6 family): transfer a fraction t of every unit's weight on src to dst
            i, j, t = c["src"], c["dst"], c["t"]
            if i != j:
                moved = t * q["W1"][:, i]
                q["W1"][:, j] += moved
                q["W1"][:, i] -= moved
        elif op == "scale_feature":
            q["W1"][:, c["feature"]] *= c["factor"]
        elif op == "copy_unit":
            # function-preserving split: dst becomes a copy of src, output shared
            s, t = c["src"], c["dst"]
            if s != t:
                q["W1"][t] = q["W1"][s]
                q["b1"][t] = q["b1"][s]
                half = 0.5 * q["w2"][s]
                q["w2"][s] = half
                q["w2"][t] = half
        elif op == "perturb_unit":
            h = c["unit"]
            sc = np.linalg.norm(q["W1"][h]) / np.sqrt(d) + 1e-8
            q["W1"][h] += c["sigma"] * sc * rng.normal(size=d)
            q["b1"][h] += c["sigma"] * sc * rng.normal()
        elif op == "reinit_unit":
            h = c["unit"]
            q["W1"][h] = rng.normal(0, np.sqrt(1.0 / d), d)
            q["b1"][h] = rng.normal(0, 0.1)
    return q


def random_program(rng, H, d):
    prog = []
    for _ in range(rng.integers(1, 4)):
        op = list(OPS)[rng.integers(len(OPS))]
        c = {"op": op}
        for k, s in OPS[op].items():
            if s[0] == "unit":
                c[k] = int(rng.integers(H))
            elif s[0] == "feature":
                c[k] = int(rng.integers(d))
            else:
                c[k] = float(rng.uniform(s[1], s[2]))
        prog.append(c)
    return prog


def refit_head(p, X, y, activation, ridge=1e-6):
    h = mlp.hidden(p, X, activation)
    A = np.column_stack([h, np.ones(len(X))])
    G = A.T @ A + ridge * len(X) * np.eye(A.shape[1])
    sol = np.linalg.solve(G, A.T @ y)
    p["w2"], p["b2"] = sol[:-1], float(sol[-1])


def repair(p, X, y, activation, steps, lr):
    """Shared repair: exact head refit, then `steps` Adam steps on the search loss
    only (no diversity term). Cost in passes = steps + 2."""
    refit_head(p, X, y, activation)
    if steps:
        mlp.train(p, X, y, activation, steps, lr=lr)
    return steps + 2
