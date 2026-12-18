"""MLP adapter (one hidden layer, R27): UA-DSL edits, sound sup-norm bound, PD-based conclusions.

f(x) = w2 . act(W1 x + b1) + b2 (wsp/mlp.py). Conclusions follow RD11: the effect curve of a
feature is its partial dependence (over the N(0,1) prior when X is None, else over X), importance
is the variance of that curve and direction its covariance with the feature, the same
definitions as the NAM adapter, so conclusions are comparable across classes.
"""
import numpy as np
from . import core, mlp, ua_dsl

LIP = {"tanh": 1.0, "relu": 1.0, "gelu": 1.13, "silu": 1.1}      # sup |act'|
ABS_MIN = {"tanh": 0.0, "relu": 0.0, "gelu": 0.18, "silu": 0.28}  # |min| of the negative lobe
N_BG = 256
N_T = 48
N_GRID = 97


def _act_bound(name, zmin, zmax):
    """Upper bound of |act(z)| for z in [zmin, zmax] (arrays)."""
    a = np.maximum(np.abs(mlp.act(name, zmin)), np.abs(mlp.act(name, zmax)))
    return np.maximum(a, ABS_MIN[name]) if name in ("gelu", "silu") else a


def _interval(W, lo, hi, c):
    """Range of W x + c over the box, per unit (W: (H, d))."""
    a, b = W * lo, W * hi
    return np.minimum(a, b).sum(1) + c, np.maximum(a, b).sum(1) + c


class MLPClass(core.ModelClass):
    name = "mlp"

    def __init__(self, activation="tanh"):
        self.activation = activation

    def copy(self, p):
        return mlp.copy(p)

    def n_features(self, p):
        return p["W1"].shape[1]

    def view(self, p):
        return mlp.copy(p)

    def predict(self, p, X):
        return mlp.forward(p, np.asarray(X, float), self.activation)

    def ops(self, p):
        H, d = p["W1"].shape
        f, dl = ("float",) + ua_dsl.FACTOR, ("float",) + ua_dsl.DELTA
        units = ("units", 0, H - 1)
        feat = ("feature", 0, d - 1)
        return {"scale_out": {"units": units, "factor": f},
                "scale_in": {"units": units, "feature": ("feature_or_all", 0, d - 1), "factor": f},
                "shift_in": {"units": units, "feature": feat, "delta": dl},
                "shift_unit": {"units": units, "delta": dl},
                "shift_bias": {"delta": dl}}

    def small_ops(self):
        return {"scale_out": ("factor", 0.85, 1.15), "scale_in": ("factor", 0.85, 1.15),
                "shift_in": ("delta", -0.2, 0.2), "shift_unit": ("delta", -0.2, 0.2),
                "shift_bias": ("delta", -0.05, 0.05)}

    def apply(self, p, prog, seed, max_len=ua_dsl.DEFAULT_MAX_LEN):
        try:
            return ua_dsl.apply_mlp(p, self.activation, prog, max_len)
        except ua_dsl.InvalidProgram as e:
            raise core.InvalidProgram(str(e))

    def sup_diff(self, p0, p, box):
        """Sound upper bound on sup_{x in box} |f_p(x) - f_p0(x)|, unit by unit:
        v a(z) - v0 a(z0) = (v - v0) a(z) + v0 (a(z) - a(z0)), |a(z) - a(z0)| <= L |z - z0|."""
        lo, hi = (np.asarray(b, float) for b in box)
        name, L = self.activation, LIP[self.activation]
        zmin, zmax = _interval(p["W1"], lo, hi, p["b1"])
        dmin, dmax = _interval(p["W1"] - p0["W1"], lo, hi, p["b1"] - p0["b1"])
        dz = np.maximum(np.abs(dmin), np.abs(dmax))
        unit = np.abs(p["w2"] - p0["w2"]) * _act_bound(name, zmin, zmax) + np.abs(p0["w2"]) * L * dz
        return float(unit.sum() + abs(p["b2"] - p0["b2"]))

    # ---- effect curves and conclusions (partial dependence)
    _bg_prior = None

    def component(self, p, j, t, X=None, n_bg=N_BG):
        """Partial dependence of feature j at points t over a fixed background (first N_BG rows of X,
        or a fixed N(0, I) sample for the prior). Exact for the unit sum: act is evaluated once per
        (t, background row, unit). Long t arrays (> N_GRID points) are computed on a grid and
        interpolated linearly, which is accurate for these smooth curves and keeps audits fast."""
        t = np.asarray(t, float)
        W, d = p["W1"], p["W1"].shape[1]
        if X is not None:
            bg = np.asarray(X)[:N_BG]
        else:
            if MLPClass._bg_prior is None or MLPClass._bg_prior.shape[1] != d:
                MLPClass._bg_prior = np.random.default_rng(54321).normal(size=(N_BG, d))
            bg = MLPClass._bg_prior
        base = bg @ W.T + p["b1"] - bg[:, [j]] * W[:, j][None, :]          # (n, H) without feature j
        g = np.linspace(t.min(), t.max(), N_GRID) if len(t) > N_GRID and t.max() > t.min() else t

        def pd(points):
            pre = base[None] + points[:, None, None] * W[:, j][None, None, :]
            return (mlp.act(self.activation, pre) @ p["w2"]).mean(1) + p["b2"]

        return pd(t) if g is t else np.interp(t, g, pd(g))

    def _grid(self, j, X):
        if X is None:
            return core.GH_X, core.GH_W
        idx = np.unique(np.linspace(0, len(X) - 1, N_T).astype(int))
        t = np.asarray(X)[idx, j]
        return t, np.full(len(t), 1.0 / len(t))

    def _stats(self, p, X):
        d = self.n_features(p)
        imp, dirn = np.empty(d), np.empty(d)
        for j in range(d):
            t, w = self._grid(j, X)
            g = self.component(p, j, t, X, n_bg=N_BG)
            m, tm = float(np.sum(w * g)), float(np.sum(w * t))
            imp[j] = float(np.sum(w * (g - m) ** 2))
            dirn[j] = float(np.sum(w * (g - m) * (t - tm)))
        return imp, dirn

    def importance(self, p, X=None):
        return self._stats(p, X)[0]

    def direction(self, p, X=None):
        return self._stats(p, X)[1]

    def describe(self, p, view="symbolic", names=None):
        H, d = p["W1"].shape
        nm = names or [f"x{j}" for j in range(d)]
        if view == "weights":
            rows = [f"  u{u}: " + " ".join(f"{p['W1'][u, j]:+.2f}*{nm[j]}" for j in range(d)) +
                    f" {p['b1'][u]:+.2f} -> {self.activation} * {p['w2'][u]:+.3f}" for u in range(H)]
            return "\n".join(rows + [f"  bias {p['b2']:+.3f}"])
        I, s = self.importance(p), self.direction(p)
        share = 100 * I / (I.sum() + 1e-300)
        grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        lines = []
        for j in range(d):
            g = self.component(p, j, grid, None, n_bg=N_BG)
            lines.append(f"  {nm[j]}: importance share {share[j]:.1f}%, direction {s[j]:+.3f}, effect at "
                         + ", ".join(f"{t:+.0f}:{v:+.3f}" for t, v in zip(grid, g)))
        return "\n".join(lines + [f"  bias {p['b2']:+.3f} (effects are partial dependence under standardized inputs, x ~ N(0,1))"])


CLASSES = {"mlp": MLPClass}


def mlp_doc(activation="tanh"):
    return (f"Model: one-hidden-layer MLP, f(x) = b0 + sum_u v_u * {activation}(W_u . x + c_u); inputs are standardized "
            "(mean 0, sd 1). Units are chosen by a selector: \"all\", \"feature:j\" (units that mainly read feature j) or a "
            "list of unit ids. Edits change weights only; nothing is trained or fitted. Factors multiply a weight: "
            "factor < 1 shrinks it, factor = 0 removes it, factor > 1 enlarges it, a negative factor reverses its sign; "
            "a delta is added.")


UA_EXAMPLE = '{"op": "scale_out", "units": "feature:2", "factor": 0.9}'
