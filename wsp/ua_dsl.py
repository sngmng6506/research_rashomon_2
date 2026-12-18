"""Unified action space (UA-DSL) for weight edits, independent of the model class (R27).

Common unit view: f(x) = b0 + sum_u v_u * act_u(W_u . x + c_u).
  NAM: unit (j, k) has W_u supported on feature j only.  MLP (one hidden layer): dense W_u.
Selectors for `units`: "all", "feature:j" (units owned by feature j), or a list of unit ids.
Owner of a unit: NAM = its feature; MLP = argmax_j |W_uj| (all-zero rows have no owner).

Ops (all deterministic, parameter-only, no data):
  scale_out(units, factor)         v_u *= factor           (0 removes, -1 reverses a unit)
  scale_in(units, feature, factor) W_uj *= factor; feature = "all": W_u and c_u *= factor
                                   (pre-activation scaling: sharper / flatter, centres stay put)
  shift_in(units, feature, delta)  c_u -= W_uj * delta     (curve moves along feature j)
  shift_unit(units, delta)         c_u += delta
  shift_bias(delta)                b0 += delta
"""
import numpy as np
from . import nam as _nam, mlp as _mlp

ACTS = _nam.ACTS
FACTOR, DELTA = (-3.0, 3.0), (-2.0, 2.0)
OPS = {
    "scale_out": {"units": "units", "factor": ("float",) + FACTOR},
    "scale_in": {"units": "units", "feature": "feature_or_all", "factor": ("float",) + FACTOR},
    "shift_in": {"units": "units", "feature": "feature", "delta": ("float",) + DELTA},
    "shift_unit": {"units": "units", "delta": ("float",) + DELTA},
    "shift_bias": {"delta": ("float",) + DELTA},
}
DEFAULT_MAX_LEN = 3


class InvalidProgram(ValueError):
    pass


def from_nam(p):
    d, h = p["W"].shape
    W = np.zeros((d * h, d))
    for j in range(d):
        W[j * h:(j + 1) * h, j] = p["W"][j]
    return {"W": W, "c": p["C"].reshape(-1).copy(), "v": p["V"].reshape(-1).copy(),
            "A": p["A"].reshape(-1).copy(), "b0": float(p["b"]),
            "owner": np.repeat(np.arange(d), h)}


def to_nam(view, like):
    d, h = like["W"].shape
    q = {k: (v.copy() if isinstance(v, np.ndarray) else float(v)) for k, v in like.items()}
    for j in range(d):
        q["W"][j] = view["W"][j * h:(j + 1) * h, j]
    q["C"] = view["c"].reshape(d, h).copy()
    q["V"] = view["v"].reshape(d, h).copy()
    q["b"] = float(view["b0"])
    return q


def from_mlp(p, activation):
    W = p["W1"].copy()
    norm = np.abs(W).max(1)
    owner = np.where(norm > 0, np.abs(W).argmax(1), -1)
    return {"W": W, "c": p["b1"].copy(), "v": p["w2"].copy(),
            "A": np.full(len(W), ACTS.index(activation), dtype=int), "b0": float(p["b2"]), "owner": owner}


def to_mlp(view, like):
    q = _mlp.copy(like)
    q["W1"], q["b1"], q["w2"], q["b2"] = view["W"].copy(), view["c"].copy(), view["v"].copy(), float(view["b0"])
    return q


def forward(view, X):
    Z = X @ view["W"].T + view["c"]
    out = np.empty_like(Z)
    for m, name in enumerate(ACTS):
        mask = view["A"] == m
        if mask.any():
            out[:, mask] = _mlp.act(name, Z[:, mask])
    return out @ view["v"] + view["b0"]


def _is_int(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _num(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and np.isfinite(v)


def resolve(sel, view):
    """Selector -> sorted unit ids."""
    n, d = view["W"].shape
    if sel == "all":
        return np.arange(n)
    if isinstance(sel, str) and sel.startswith("feature:"):
        try:
            j = int(sel.split(":", 1)[1])
        except ValueError:
            raise InvalidProgram(f"bad selector {sel!r}")
        if not 0 <= j < d:
            raise InvalidProgram(f"selector {sel!r} out of range")
        ids = np.flatnonzero(view["owner"] == j)
        if len(ids) == 0:
            raise InvalidProgram(f"selector {sel!r} selects no unit")
        return ids
    if isinstance(sel, list) and sel and all(_is_int(u) and 0 <= u < n for u in sel) and len(set(sel)) == len(sel):
        return np.array(sorted(sel))
    raise InvalidProgram(f"bad selector {sel!r}")


def validate(prog, view, max_len=DEFAULT_MAX_LEN):
    if not isinstance(prog, list) or not 1 <= len(prog) <= max_len:
        raise InvalidProgram(f"program must be a list of 1..{max_len} commands")
    d = view["W"].shape[1]
    for c in prog:
        if not isinstance(c, dict) or c.get("op") not in OPS:
            raise InvalidProgram(f"unknown op in {c!r}")
        spec = OPS[c["op"]]
        if set(c) - {"op"} != set(spec):
            raise InvalidProgram(f"wrong arguments for {c['op']}")
        for k, s in spec.items():
            v = c[k]
            if s == "units":
                resolve(v, view)
            elif s == "feature":
                if not _is_int(v) or not 0 <= v < d:
                    raise InvalidProgram(f"{c['op']}.{k}={v!r} out of range")
            elif s == "feature_or_all":
                if v != "all" and (not _is_int(v) or not 0 <= v < d):
                    raise InvalidProgram(f"{c['op']}.{k}={v!r} out of range")
            elif not _num(v) or not s[1] <= v <= s[2]:
                raise InvalidProgram(f"{c['op']}.{k}={v!r} out of range")


def apply_view(view, prog, max_len=DEFAULT_MAX_LEN):
    validate(prog, view, max_len)
    q = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in view.items()}
    for c in prog:
        op = c["op"]
        if op == "shift_bias":
            q["b0"] = float(q["b0"] + c["delta"])
            continue
        U = resolve(c["units"], q)
        if op == "scale_out":
            q["v"][U] *= c["factor"]
        elif op == "scale_in":
            if c["feature"] == "all":
                q["W"][U] *= c["factor"]
                q["c"][U] *= c["factor"]
            else:
                q["W"][U, c["feature"]] *= c["factor"]
        elif op == "shift_in":
            q["c"][U] -= q["W"][U, c["feature"]] * c["delta"]
        elif op == "shift_unit":
            q["c"][U] += c["delta"]
    return q


def apply_nam(p, prog, max_len=DEFAULT_MAX_LEN):
    return to_nam(apply_view(from_nam(p), prog, max_len), p)


def apply_mlp(p, activation, prog, max_len=DEFAULT_MAX_LEN):
    return to_mlp(apply_view(from_mlp(p, activation), prog, max_len), p)


def random_program(rng, view, max_len=DEFAULT_MAX_LEN):
    n, d = view["W"].shape
    owners = [j for j in range(d) if (view["owner"] == j).any()]

    def selector():
        r = rng.integers(3)
        if r == 0:
            return "all"
        if r == 1:
            return f"feature:{int(rng.choice(owners))}"
        return [int(rng.integers(n))]

    prog = []
    for _ in range(int(rng.integers(1, max_len + 1))):
        op = list(OPS)[int(rng.integers(len(OPS)))]
        c = {"op": op}
        for k, s in OPS[op].items():
            if s == "units":
                c[k] = selector()
            elif s == "feature":
                c[k] = int(rng.integers(d))
            elif s == "feature_or_all":
                c[k] = "all" if rng.random() < 0.25 else int(rng.integers(d))
            else:
                c[k] = float(rng.uniform(s[1], s[2]))
        prog.append(c)
    return prog


def search_space(n_units, d, max_len=DEFAULT_MAX_LEN):
    """Number of discrete command shapes (op x selector x feature) and of programs up to max_len;
    continuous arguments not counted. Recorded in the lock file for every arm."""
    sel = 1 + d + n_units
    per = {"scale_out": sel, "scale_in": sel * (d + 1), "shift_in": sel * d, "shift_unit": sel, "shift_bias": 1}
    cmd = sum(per.values())
    return {"commands": cmd, "programs": sum(cmd ** L for L in range(1, max_len + 1))}


OPS_DOC = """Edit language (unit view: f(x) = b0 + sum_u v_u*act(W_u.x + c_u); units are chosen by a selector:
"all", "feature:j" (units that mainly read feature j), or a list of unit ids):
- scale_out(units, factor in [-3,3]): v_u *= factor (0 removes a unit, -1 reverses it).
- scale_in(units, feature, factor in [-3,3]): W_uj *= factor; feature "all" scales the whole pre-activation (sharper if |factor|>1).
- shift_in(units, feature, delta in [-2,2]): the curve of those units moves along feature j by delta.
- shift_unit(units, delta in [-2,2]): c_u += delta.
- shift_bias(delta in [-2,2]): b0 += delta.
A program is a list of 1..L such commands."""
