"""Conclusion types, independent of the model class (RD11).

A conclusion is a claim about the reference model f0 that an auditor would act on. Each
type turns a model into values, emits f0's conclusions that hold with a declared margin,
and checks which of them a candidate breaks. Types need only two primitives from the
model-class adapter:
  mc.component(p, j, t, X=None)   effect curve of feature j at points t (NAM: g_j(t) exactly;
                                  default: partial dependence over X, or over the N(0,I) prior)
  mc.predict(p, X)                predictions
With X=None values are computed under the RD8 prior (label-free search); with X they are
computed on data (final verification on test). Keys do not contain values, so a conclusion
emitted under the prior can be checked on test.

Declared audit parameters (fixed before search): min_share, location tolerance delta,
monotone tolerance, minimum margins, decision points and threshold.
"""
import numpy as np
from . import core

GRID_PRIOR = np.linspace(-2.0, 2.0, 81)


def _grid(X, j, n=81):
    if X is None:
        return GRID_PRIOR
    lo, hi = np.quantile(X[:, j], [0.02, 0.98])
    return np.linspace(lo, hi, n)


def _points(X, j):
    """Points and weights at which a feature's effect is averaged."""
    if X is None:
        return core.GH_X, core.GH_W
    return X[:, j], np.full(len(X), 1.0 / len(X))


class Importance:
    """top1 and pairwise order of effect variance. Margin of an order: relative gap
    (I_hi - I_lo) / I_hi."""
    name = "importance"
    doc = ("top1:j = feature j has the largest importance (variance of its effect curve over the inputs); "
           "order:a>b = importance(a) >= importance(b)")

    def __init__(self, min_share=0.05, min_gap=0.1):
        self.min_share, self.min_gap = min_share, min_gap

    def values(self, mc, p, X=None):
        out = []
        for j in range(mc.n_features(p)):
            t, w = _points(X, j)
            g = mc.component(p, j, t, X)
            m = float(np.sum(w * g))
            out.append(float(np.sum(w * (g - m) ** 2)))
        return np.array(out)

    def make(self, mc, f0, X=None):
        I = self.values(mc, f0, X)
        share = I / (I.sum() + 1e-300)
        top = int(np.argmax(I))
        second = np.sort(I)[-2] if len(I) > 1 else 0.0
        out = [{"key": f"top1:{top}", "type": "top1", "j": top, "margin": float(1 - second / (I[top] + 1e-300))}]
        d = len(I)
        for j in range(d):
            for k in range(j + 1, d):
                if min(share[j], share[k]) < self.min_share:
                    continue
                hi, lo = (j, k) if I[j] >= I[k] else (k, j)
                gap = float(1 - I[lo] / I[hi])
                if gap >= self.min_gap:
                    out.append({"key": f"order:{hi}>{lo}", "type": "order", "hi": hi, "lo": lo, "margin": gap})
        if out[0]["margin"] < self.min_gap:
            out = out[1:]
        return out

    def scores(self, mc, p, concl, X=None):
        I = self.values(mc, p, X)
        tot = I.sum() + 1e-300
        out = {}
        for c in concl:
            if c["type"] == "top1":
                out[c["key"]] = float((I[c["j"]] - np.max(np.delete(I, c["j"]))) / tot)
            else:
                out[c["key"]] = float((I[c["hi"]] - I[c["lo"]]) / tot)
        return out

    def broken(self, mc, p, concl, X=None):
        I = self.values(mc, p, X)
        bad = []
        for c in concl:
            if c["type"] == "top1" and int(np.argmax(I)) != c["j"]:
                bad.append(c["key"])
            elif c["type"] == "order" and I[c["hi"]] < I[c["lo"]]:
                bad.append(c["key"])
        return bad


class Direction:
    """sign:j+/- = overall direction of feature j's effect (covariance of effect and input)."""
    name = "direction"
    doc = "sign:j+ / sign:j- = overall direction of feature j's effect (increasing / decreasing)"

    def __init__(self, min_share=0.05, min_margin=0.2):
        self.min_share, self.min_margin = min_share, min_margin

    def values(self, mc, p, X=None):
        cov, var = [], []
        for j in range(mc.n_features(p)):
            t, w = _points(X, j)
            g = mc.component(p, j, t, X)
            gm, tm = np.sum(w * g), np.sum(w * t)
            cov.append(float(np.sum(w * (g - gm) * (t - tm))))
            var.append(float(np.sum(w * (g - gm) ** 2)))
        return np.array(cov), np.array(var)

    def make(self, mc, f0, X=None):
        cov, var = self.values(mc, f0, X)
        share = var / (var.sum() + 1e-300)
        out = []
        for j in range(len(cov)):
            if share[j] < self.min_share:
                continue
            # margin: |corr(effect, input)|; 1 for a linear effect, ~0 for a symmetric one
            t, w = _points(X, j)
            sd_t = float(np.sqrt(np.sum(w * (t - np.sum(w * t)) ** 2)))
            corr = cov[j] / (np.sqrt(var[j]) * sd_t + 1e-300)
            if abs(corr) >= self.min_margin:
                s = int(np.sign(cov[j]))
                out.append({"key": f"sign:{j}{'+' if s > 0 else '-'}", "type": "sign", "j": j, "sign": s,
                            "margin": float(abs(corr))})
        return out

    def scores(self, mc, p, concl, X=None):
        cov, var = self.values(mc, p, X)
        out = {}
        for c in concl:
            t, w = _points(X, c["j"])
            sd_t = float(np.sqrt(np.sum(w * (t - np.sum(w * t)) ** 2)))
            out[c["key"]] = float(c["sign"] * cov[c["j"]] / (np.sqrt(var[c["j"]]) * sd_t + 1e-300))
        return out

    def broken(self, mc, p, concl, X=None):
        cov, _ = self.values(mc, p, X)
        return [c["key"] for c in concl if np.sign(cov[c["j"]]) != c["sign"]]


class Shape:
    """Shape conclusions on each important feature's effect curve (grid over [-2, 2] under
    the prior, or the 2-98% data range):
      mono:j+ / mono:j-  effect is monotone over the range (slopes may dip below 0 by
                         tol x mean |slope|)
      thr:j              threshold effect: the steepest point lies at t0 (within delta) and
                         slope there is >= conc x mean |slope|
      peak:j+ / peak:j-  interior maximum / minimum at t0 (within delta) with prominence
                         >= prom x amplitude
    Keys carry no location; t0 is stored and compared within delta."""
    name = "shape"
    doc = ("mono:j+ / mono:j- = feature j's effect is monotone increasing / decreasing over the input range; "
           "thr:j = feature j has a threshold effect (steepest change) at a stated location; "
           "peak:j+ / peak:j- = feature j's effect has an interior maximum / minimum at a stated location")

    def __init__(self, min_share=0.05, delta=0.3, tol=0.05, conc=2.0, prom=0.1):
        self.min_share, self.delta, self.tol, self.conc, self.prom = min_share, delta, tol, conc, prom

    def _feat(self, mc, p, j, X, rng=None):
        t = _grid(X, j) if rng is None else np.linspace(rng[0], rng[1], 81)
        g = mc.component(p, j, t, X)
        s = np.diff(g) / np.diff(t)
        tm = 0.5 * (t[1:] + t[:-1])
        amp = float(g.max() - g.min())
        ms = float(np.mean(np.abs(s))) + 1e-300
        i_st = int(np.argmax(np.abs(s)))
        feats = {"amp": amp, "mean_slope": ms, "min_up": float(s.min()) / ms, "min_down": float(-s.max()) / ms,
                 "thr_loc": float(tm[i_st]), "thr_conc": float(abs(s[i_st]) / ms)}
        ends = max(g[0], g[-1]), min(g[0], g[-1])
        i_max, i_min = int(np.argmax(g)), int(np.argmin(g))
        feats["peak+"] = (float(t[i_max]), float((g[i_max] - ends[0]) / (amp + 1e-300))) if 0 < i_max < len(t) - 1 else (None, 0.0)
        feats["peak-"] = (float(t[i_min]), float((ends[1] - g[i_min]) / (amp + 1e-300))) if 0 < i_min < len(t) - 1 else (None, 0.0)
        return feats

    def _shares(self, mc, p, X):
        I = Importance().values(mc, p, X)
        return I / (I.sum() + 1e-300)

    def make(self, mc, f0, X=None):
        share = self._shares(mc, f0, X)
        out = []
        for j in range(mc.n_features(f0)):
            if share[j] < self.min_share:
                continue
            t = _grid(X, j)
            rng = (float(t[0]), float(t[-1]))
            f = self._feat(mc, f0, j, X, rng)
            for sgn, key in ((1, "min_up"), (-1, "min_down")):
                if f[key] >= -self.tol:
                    out.append({"key": f"mono:{j}{'+' if sgn > 0 else '-'}", "type": "mono", "j": j, "sign": sgn,
                                "margin": float(f[key] + self.tol), "range": rng})
            if f["thr_conc"] >= self.conc:
                out.append({"key": f"thr:{j}", "type": "thr", "j": j, "t0": f["thr_loc"],
                            "margin": float(f["thr_conc"] / self.conc - 1), "range": rng})
            for kind in ("peak+", "peak-"):
                loc, pr = f[kind]
                if loc is not None and pr >= self.prom:
                    out.append({"key": f"peak:{j}{kind[-1]}", "type": "peak", "j": j, "kind": kind, "t0": loc,
                                "margin": float(pr / self.prom - 1), "range": rng})
        return out

    def broken(self, mc, p, concl, X=None):
        cache, bad = {}, []
        for c in concl:
            j = c["j"]
            ck = (j, tuple(c.get("range", ())))
            if ck not in cache:
                cache[ck] = self._feat(mc, p, j, X, c.get("range"))
            f = cache[ck]
            if c["type"] == "mono":
                ok = f["min_up" if c["sign"] > 0 else "min_down"] >= -self.tol
            elif c["type"] == "thr":
                ok = f["thr_conc"] >= self.conc and abs(f["thr_loc"] - c["t0"]) <= self.delta
            else:
                loc, pr = f[c["kind"]]
                ok = loc is not None and pr >= self.prom and abs(loc - c["t0"]) <= self.delta
            if not ok:
                bad.append(c["key"])
        return bad

    def scores(self, mc, p, concl, X=None):
        cache, out = {}, {}
        for c in concl:
            j = c["j"]
            ck = (j, tuple(c.get("range", ())))
            if ck not in cache:
                cache[ck] = self._feat(mc, p, j, X, c.get("range"))
            f = cache[ck]
            if c["type"] == "mono":
                out[c["key"]] = float(f["min_up" if c["sign"] > 0 else "min_down"] + self.tol)
            elif c["type"] == "thr":
                out[c["key"]] = float(min(f["thr_conc"] / self.conc - 1, 1 - abs(f["thr_loc"] - c["t0"]) / self.delta))
            else:
                loc, pr = f[c["kind"]]
                out[c["key"]] = -1.0 if loc is None else float(min(pr / self.prom - 1, 1 - abs(loc - c["t0"]) / self.delta))
        return out

    def describe(self, c):
        if c["type"] in ("thr", "peak"):
            return f"{c['key']} (location {c['t0']:+.2f}, tolerance {self.delta})"
        return c["key"]


class Decision:
    """dec:k+ / dec:k- = at declared operating point z_k the prediction is above / below the
    declared threshold tau. Operating points and tau are part of the audit question, so the
    same check applies under the prior and on test. Margin: |f0(z_k) - tau| / sd_prior(f0)."""
    name = "decision"
    doc = "dec:k+ / dec:k- = at declared operating point k the prediction is above / below the declared threshold"

    def __init__(self, Z, tau, min_margin=0.05, max_points=10):
        self.Z, self.tau, self.min_margin, self.max_points = np.asarray(Z, float), float(tau), min_margin, max_points
        self._sd = None

    def make(self, mc, f0, X=None):
        f = mc.predict(f0, self.Z)
        sd = float(np.std(mc.predict(f0, np.random.default_rng(1).normal(size=(4000, self.Z.shape[1])))))
        m = np.abs(f - self.tau) / (sd + 1e-300)
        idx = [k for k in np.argsort(m) if m[k] >= self.min_margin][: self.max_points]
        return [{"key": f"dec:{k}{'+' if f[k] > self.tau else '-'}", "type": "dec", "k": int(k),
                 "sign": 1 if f[k] > self.tau else -1, "margin": float(m[k])} for k in sorted(idx)]

    def describe(self, c):
        z = ", ".join(f"{v:+.2f}" for v in self.Z[c["k"]])
        return f"{c['key']} (operating point x = ({z}), threshold {self.tau:.3f})"

    def scores(self, mc, p, concl, X=None):
        f = mc.predict(p, self.Z)
        sd = float(np.std(mc.predict(p, np.random.default_rng(1).normal(size=(4000, self.Z.shape[1]))))) + 1e-300
        return {c["key"]: float(c["sign"] * (f[c["k"]] - self.tau) / sd) for c in concl}

    def broken(self, mc, p, concl, X=None):
        if not concl:
            return []
        f = mc.predict(p, self.Z)
        return [c["key"] for c in concl if np.sign(f[c["k"]] - self.tau) != c["sign"]]


class AuditSet:
    """A declared set of conclusion types. make() returns f0's conclusions (each tagged with
    its type); flips() returns the keys a candidate breaks."""

    def __init__(self, types):
        self.types = list(types)
        self._by_name = {t.name: t for t in self.types}

    def make(self, mc, f0, X=None):
        out = []
        for t in self.types:
            for c in t.make(mc, f0, X):
                c["family"] = t.name
                out.append(c)
        return out

    def flips(self, mc, p, concl, X=None):
        bad = []
        for t in self.types:
            cs = [c for c in concl if c["family"] == t.name]
            if cs:
                bad += t.broken(mc, p, cs, X)
        return bad

    def scores(self, mc, p, concl, X=None):
        out = {}
        for t in self.types:
            cs = [c for c in concl if c["family"] == t.name]
            if cs:
                out.update(t.scores(mc, p, cs, X))
        return out

    def doc(self):
        return "\n".join(f"- {t.doc}" for t in self.types)

    def describe(self, c):
        t = self._by_name[c["family"]]
        return t.describe(c) if hasattr(t, "describe") else c["key"]


DEFAULT_TYPES = ("importance", "direction", "shape")


def default_audit(n_features, decision=None):
    ts = [Importance(), Direction(), Shape()]
    if decision is not None:
        ts.append(decision)
    return AuditSet(ts)
