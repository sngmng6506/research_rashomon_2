"""Model-class adapters for the core (RD9): linear/GLM (exact reference) and additive
NAM/GAM (exact 1-D certificates). MLP and tree ensembles come later."""
import math
import numpy as np
from . import core, nam, nam_dsl, symbolic
from .strategy import ops_spec as _nam_ops_spec

LIP = {"tanh": 1.0, "relu": 1.0, "gelu": 1.13, "silu": 1.1}   # sup |act'| (gelu 1.129, silu 1.0998)


class LinearClass(core.ModelClass):
    """f(x) = beta . x + b. Every quantity is exact: the reference class."""
    name = "linear"

    def fit(self, X, y):
        A = np.column_stack([X, np.ones(len(X))])
        sol = np.linalg.lstsq(A, y, rcond=None)[0]
        return {"beta": sol[:-1], "b": float(sol[-1])}

    def copy(self, p):
        return {"beta": p["beta"].copy(), "b": float(p["b"])}

    def n_features(self, p):
        return len(p["beta"])

    def view(self, p):
        return self.copy(p)

    def predict(self, p, X):
        return X @ p["beta"] + p["b"]

    def ops(self, p):
        d = len(p["beta"])
        return {"scale_coef": {"feature": ("feature", 0, d - 1), "factor": ("float", -2.0, 2.0)},
                "shift_coef": {"feature": ("feature", 0, d - 1), "delta": ("float", -1.0, 1.0)},
                "flip_coef": {"feature": ("feature", 0, d - 1)},
                "shift_bias": {"delta": ("float", -2.0, 2.0)}}

    def small_ops(self):
        return {"scale_coef": ("factor", 0.85, 1.15), "shift_coef": ("delta", -0.05, 0.05),
                "shift_bias": ("delta", -0.05, 0.05)}

    def apply(self, p, prog, seed):
        spec = self.ops(p)
        if not isinstance(prog, list) or not 1 <= len(prog) <= 3:
            raise core.InvalidProgram("program must be a list of 1..3 commands")
        q = self.copy(p)
        for c in prog:
            if not isinstance(c, dict) or c.get("op") not in spec or set(c) - {"op"} != set(spec[c["op"]]):
                raise core.InvalidProgram(f"bad command {c!r}")
            for a, s in spec[c["op"]].items():
                v = c[a]
                if s[0] == "feature" and not (isinstance(v, (int, np.integer)) and s[1] <= v <= s[2]):
                    raise core.InvalidProgram(f"{a}={v!r}")
                if s[0] == "float" and not (isinstance(v, (int, float)) and s[1] <= v <= s[2]):
                    raise core.InvalidProgram(f"{a}={v!r}")
            op = c["op"]
            if op == "scale_coef":
                q["beta"][c["feature"]] *= c["factor"]
            elif op == "shift_coef":
                q["beta"][c["feature"]] += c["delta"]
            elif op == "flip_coef":
                q["beta"][c["feature"]] *= -1
            else:
                q["b"] += c["delta"]
        return q

    def sup_diff(self, p0, p, box):
        lo, hi = box
        db, dc = p["beta"] - p0["beta"], p["b"] - p0["b"]
        mx = np.sum(np.maximum(db * lo, db * hi)) + dc
        mn = np.sum(np.minimum(db * lo, db * hi)) + dc
        return float(max(mx, -mn))                     # exact sup of |linear function| on a box

    def component(self, p, j, t, X=None):
        return p["beta"][j] * np.asarray(t, float)

    def prior_rms_diff(self, p0, p):
        db, dc = p["beta"] - p0["beta"], p["b"] - p0["b"]
        return float(np.sqrt(np.sum(db ** 2) + dc ** 2))      # exact under N(0, I)

    def importance(self, p, X=None):
        v = np.ones(len(p["beta"])) if X is None else X.var(0)
        return p["beta"] ** 2 * v

    def direction(self, p, X=None):
        v = np.ones(len(p["beta"])) if X is None else X.var(0)
        return p["beta"] * v

    def describe(self, p):
        return "\n".join(f"  x_{j}: coefficient {b:+.3f}" for j, b in enumerate(p["beta"])) + f"\n  bias {p['b']:+.3f}"


class AdditiveClass(core.ModelClass):
    """NAM: f(x) = sum_j g_j(x_j) + b. Certificate: per feature, the max of |g_j - g0_j|
    on a fine grid plus a Lipschitz correction for the gaps between grid points, summed
    over features, plus |db|. Sound for every x in the box."""
    name = "additive"

    def __init__(self, n_grid=401):
        self.n_grid = n_grid

    def copy(self, p):
        return nam.copy(p)

    def n_features(self, p):
        return p["W"].shape[0]

    def view(self, p):
        return {"W": p["W"].copy(), "C": p["C"].copy(), "V": p["V"].copy(), "b": float(p["b"]), "A": p["A"].copy()}

    def predict(self, p, X):
        return nam.forward(p, X, None)

    def ops(self, p):
        return _nam_ops_spec(*p["W"].shape)

    def small_ops(self):
        return {"scale_shape": ("factor", 0.85, 1.15), "smooth": ("factor", 0.85, 1.0),
                "sharpen": ("factor", 1.0, 1.15), "perturb_shape": ("sigma", 0.0, 0.15),
                "scale_unit_input": ("factor", 0.85, 1.15), "shift_unit": ("delta", -0.2, 0.2),
                "scale_unit_output": ("factor", 0.85, 1.15), "shift_bias": ("delta", -0.05, 0.05),
                "shift_input": ("delta", -0.2, 0.2)}

    def apply(self, p, prog, seed):
        try:
            return nam_dsl.apply(p, prog, seed)
        except nam_dsl.InvalidProgram as e:
            raise core.InvalidProgram(str(e))

    @staticmethod
    def _lip_diff(p0, p, j):
        """Lipschitz bound of g_j - g0_j. A unit whose input weights and activation are
        unchanged contributes |V - V0| |W| L_act; any other unit |V W| L + |V0 W0| L0."""
        tot = 0.0
        for u in range(p["W"].shape[1]):
            L = LIP[nam.ACTS[p["A"][j, u]]]
            L0 = LIP[nam.ACTS[p0["A"][j, u]]]
            same = p["A"][j, u] == p0["A"][j, u] and p["W"][j, u] == p0["W"][j, u] and p["C"][j, u] == p0["C"][j, u]
            if same:
                tot += abs(p["V"][j, u] - p0["V"][j, u]) * abs(p["W"][j, u]) * L
            else:
                tot += abs(p["V"][j, u] * p["W"][j, u]) * L + abs(p0["V"][j, u] * p0["W"][j, u]) * L0
        return tot

    def sup_diff(self, p0, p, box):
        lo, hi = box
        total = abs(p["b"] - p0["b"])
        for j in range(p["W"].shape[0]):
            g = np.linspace(lo[j], hi[j], self.n_grid)
            diff = symbolic.shape_on_grid(p, j, g) - symbolic.shape_on_grid(p0, j, g)
            h = (hi[j] - lo[j]) / (self.n_grid - 1)
            total += float(np.max(np.abs(diff))) + self._lip_diff(p0, p, j) * h / 2
        return total

    def component(self, p, j, t, X=None):
        return symbolic.shape_on_grid(p, j, np.asarray(t, float))

    def prior_rms_diff(self, p0, p):
        """Exact under independent N(0,1) inputs (Gauss-Hermite per feature):
        E[(sum_j d_j + db)^2] = sum_j Var d_j + (sum_j E d_j + db)^2."""
        var, mean = 0.0, p["b"] - p0["b"]
        for j in range(p["W"].shape[0]):
            dj = symbolic.shape_on_grid(p, j, core.GH_X) - symbolic.shape_on_grid(p0, j, core.GH_X)
            m = float(np.sum(core.GH_W * dj))
            var += float(np.sum(core.GH_W * (dj - m) ** 2))
            mean += m
        return float(np.sqrt(var + mean ** 2))

    def importance(self, p, X=None):
        if X is not None:
            return nam.importance(p, X, None)
        out = []
        for j in range(p["W"].shape[0]):
            v = symbolic.shape_on_grid(p, j, core.GH_X)
            m = float(np.sum(core.GH_W * v))
            out.append(float(np.sum(core.GH_W * (v - m) ** 2)))
        return np.array(out)

    def direction(self, p, X=None):
        if X is not None:
            return nam.direction(p, X, None)
        return np.array([float(np.sum(core.GH_W * symbolic.shape_on_grid(p, j, core.GH_X) * core.GH_X))
                         for j in range(p["W"].shape[0])])

    def describe(self, p, view="symbolic", names=None):
        if view == "symbolic":
            return symbolic.text(p, names) if names is not None else symbolic.text(p)
        d, h = p["W"].shape
        lines = [f"  feature {j}: " + "; ".join(
            f"u{u}:W={p['W'][j, u]:.2f},C={p['C'][j, u]:.2f},V={p['V'][j, u]:.3f},{nam.ACTS[p['A'][j, u]]}"
            for u in range(h)) for j in range(d)]
        return "\n".join(lines + [f"  bias b={p['b']:.3f}"])


CLASSES = {"linear": LinearClass, "additive": AdditiveClass}
