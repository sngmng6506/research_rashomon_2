"""Weights-only symbolic summaries of NAM shape functions (R18).

Each g_j is evaluated on a fixed input grid (standardized units, no data) and
described by the simplest expression from a small library that reaches R^2 >= 0.98
(otherwise the best-fitting one). The model is never changed: this is a reading aid
for the LLM. Additive constants are dropped (they are interchangeable with the bias).
"""
import numpy as np
from . import nam

GRID = np.linspace(-3, 3, 61)
INNER = (GRID >= -2) & (GRID <= 2)


def shape_on_grid(p, j, grid=GRID):
    Z = grid[:, None] * p["W"][j][None, :] + p["C"][j][None, :]
    H = np.empty_like(Z)
    for m, name in enumerate(nam.ACTS):
        mask = p["A"][j] == m
        if mask.any():
            H[:, mask] = nam._act(name, Z[:, mask])
    return H @ p["V"][j]


def _candidates(x):
    """(complexity, label template, basis matrix builder)."""
    c = []
    c.append((1, "{a}*x", [x]))
    for k in (0.3, 0.5, 1.0, 1.5, 2.0, 3.0):
        c.append((2, "{a}*tanh(%gx)" % k, [np.tanh(k * x)]))
    c.append((2, "{a}*x + {b}*x^2", [x, x ** 2]))
    for t in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        c.append((3, "{a}*x + {b}*max(0, x%+g)" % (-t), [x, np.maximum(0, x - t)]))
    for k in (0.5, 1.0, 1.5, 2.0, 3.0):
        c.append((3, "{a}*sin(%gx)" % k, [np.sin(k * x)]))
    for k in (-1.0, -0.5, 0.5, 1.0):
        c.append((3, "{a}*exp(%gx)" % k, [np.exp(k * x)]))
    c.append((3, "{a}*x + {b}*x^2 + {c}*x^3", [x, x ** 2, x ** 3]))
    return c


def fit(y, x=GRID, r2_target=0.98):
    yc = y - y.mean()
    ss = float(np.sum(yc ** 2))
    if ss < 1e-10 * len(y):
        return {"expr": "0 (flat)", "r2": 1.0, "complexity": 0}
    best = None
    for comp, tmpl, basis in _candidates(x):
        B = np.column_stack([b - b.mean() for b in basis])
        coef, *_ = np.linalg.lstsq(B, yc, rcond=None)
        r2 = 1 - float(np.sum((yc - B @ coef) ** 2)) / ss
        names = ["a", "b", "c"][:len(coef)]
        expr = tmpl.format(**{n: f"{v:.2f}" for n, v in zip(names, coef)})
        cand = {"expr": expr, "r2": r2, "complexity": comp}
        if r2 >= r2_target:
            if best is None or best["r2"] < r2_target or comp < best["complexity"] or \
               (comp == best["complexity"] and r2 > best["r2"]):
                best = cand
        elif best is None or (best["r2"] < r2_target and r2 > best["r2"]):
            best = cand
    return best


def describe_feature(p, j):
    g = shape_on_grid(p, j)
    f = fit(g)
    gi = g[INNER]
    d = np.diff(gi)
    slope = float(np.polyfit(GRID[INNER], gi, 1)[0])
    mono = "increasing" if np.all(d >= -1e-6) else "decreasing" if np.all(d <= 1e-6) else "non-monotone"
    acts = ", ".join(f"{nam.ACTS[m]}x{int((p['A'][j] == m).sum())}" for m in range(len(nam.ACTS)) if (p["A"][j] == m).any())
    return {"feature": j, "expr": f["expr"], "fit_r2": round(f["r2"], 3),
            "amplitude": round(float(gi.max() - gi.min()), 3), "slope": round(slope, 3),
            "shape": mono, "activations": acts}


def describe(p, names=None):
    out = []
    for j in range(p["W"].shape[0]):
        d = describe_feature(p, j)
        if names:
            d["name"] = names[j]
        out.append(d)
    return out


def text(p, names=None):
    lines = []
    for d in describe(p, names):
        nm = f" ({d['name']})" if "name" in d else ""
        lines.append(f"  g_{d['feature']}{nm}: {d['expr']}  [fit R2 {d['fit_r2']}, amplitude on [-2,2] {d['amplitude']}, "
                     f"slope {d['slope']}, {d['shape']}; units: {d['activations']}]")
    return "\n".join(lines)
