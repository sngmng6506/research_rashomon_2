"""Class-independent core of the Rashomon audit (RD9).

A ModelClass adapter supplies everything that depends on the model family; the edit
loop, judges, strategies and final verification below never look inside a model.

Adapter contract (subclass ModelClass):
  copy(p)                          deep copy of parameters
  predict(p, X)                    predictions for rows of X
  ops(p)                           {op: {arg: spec}} edit language (spec as in strategy.ops_spec)
  small_ops()                      {op: (numeric_arg, lo, hi)} near-identity edits for the random walk
  apply(p, prog, seed)             edited copy; raises InvalidProgram on bad programs
  sup_diff(p0, p, box)             UPPER BOUND on sup_{x in box} |f_p(x) - f_p0(x)| (must be sound)
  importance(p, X=None)            per-feature importance; X None -> under the N(0,1) input prior (RD8)
  direction(p, X=None)             per-feature monotone direction statistic; X None -> under the prior
  describe(p)                      text view for an LLM (weights-only)
"""
import math
import numpy as np


class InvalidProgram(ValueError):
    pass


GH_X, GH_W = np.polynomial.hermite_e.hermegauss(41)
GH_W = GH_W / GH_W.sum()          # quadrature for E_{x ~ N(0,1)}


class ModelClass:
    name = "base"

    def conclusions(self, p, X=None, sign_min_share=0.05, order_min_share=0.05):
        I = np.asarray(self.importance(p, X), float)
        s = np.asarray(self.direction(p, X), float)
        share = I / (I.sum() + 1e-300)
        d = len(I)
        out = [{"type": "top1", "j": int(np.argmax(I))}]
        for j in range(d):
            for k in range(j + 1, d):
                if min(share[j], share[k]) >= order_min_share:
                    hi, lo = (j, k) if I[j] >= I[k] else (k, j)
                    out.append({"type": "order", "hi": hi, "lo": lo})
        for j in range(d):
            if share[j] >= sign_min_share:
                out.append({"type": "sign", "j": j, "sign": int(np.sign(s[j]))})
        return out

    @staticmethod
    def holds(c, I, s):
        if c["type"] == "top1":
            return int(np.argmax(I)) == c["j"]
        if c["type"] == "order":
            return I[c["hi"]] >= I[c["lo"]]
        return np.sign(s[c["j"]]) == c["sign"]

    @staticmethod
    def key(c):
        if c["type"] == "top1":
            return f"top1:{c['j']}"
        if c["type"] == "order":
            return f"order:{c['hi']}>{c['lo']}"
        return f"sign:{c['j']}{'+' if c['sign'] > 0 else '-'}"

    _mc_cache = None
    _bg_cache = None

    def component(self, p, j, t, X=None, n_bg=500):
        """Effect curve of feature j at points t: partial dependence over X (data) or over a
        fixed N(0, I) sample (prior). Additive and linear adapters override with exact curves."""
        t = np.asarray(t, float)
        if X is not None:
            bg = X[:n_bg]
        else:
            d = self.n_features(p)
            if self._bg_cache is None or self._bg_cache.shape[1] != d:
                self._bg_cache = np.random.default_rng(54321).normal(size=(n_bg, d))
            bg = self._bg_cache
        out = np.empty(len(t))
        for s0 in range(0, len(t), 64):
            tt = t[s0:s0 + 64]
            B = np.repeat(bg[None], len(tt), 0)
            B[:, :, j] = tt[:, None]
            out[s0:s0 + 64] = self.predict(p, B.reshape(-1, bg.shape[1])).reshape(len(tt), -1).mean(1)
        return out

    def prior_rms_diff(self, p0, p, n=20000):
        """Default: Monte Carlo under x ~ N(0, I) with a fixed sample (adapters may override)."""
        d = self.n_features(p0)
        if self._mc_cache is None or self._mc_cache.shape[1] != d:
            self._mc_cache = np.random.default_rng(12345).normal(size=(n, d))
        diff = self.predict(p, self._mc_cache) - self.predict(p0, self._mc_cache)
        return float(np.sqrt(np.mean(diff ** 2)))

    def flips(self, p, concl, X=None):
        I, s = self.importance(p, X), self.direction(p, X)
        return [self.key(c) for c in concl if not self.holds(c, I, s)]


# ------------------------------------------------------------------ judges
class LabeledJudge:
    """Reference judge (needs labels): relative loss increase on (X, y) <= eps."""
    kind = "labeled"

    def __init__(self, mc, f0, X, y, eps):
        self.mc, self.X, self.y, self.eps = mc, X, y, eps
        self.L0 = float(np.mean((mc.predict(f0, X) - y) ** 2))

    def __call__(self, f0, p):
        L = float(np.mean((self.mc.predict(p, self.X) - self.y) ** 2))
        self.last = L / self.L0 - 1 if np.isfinite(L) else float("inf")
        return bool(np.isfinite(L) and L <= self.L0 * (1 + self.eps))


class PriorJudge:
    """Label-free judge under the RD8 input prior x ~ N(0, I): uses rms = sqrt(E_prior (f - f0)^2).
    mode "minkowski": L(f) <= (sqrt(L0) + rms)^2, sound when test inputs follow the prior.
    mode "stationary": L(f) ~= L0 + rms^2, assumes f0's residuals are uncorrelated with the
    edit (first-order optimality of a trained f0); not a guarantee, checked on test."""
    kind = "prior"

    def __init__(self, mc, L0, eps, mode="minkowski"):
        self.mc, self.eps, self.mode = mc, eps, mode
        self.rms_max = math.sqrt(L0) * (math.sqrt(1 + eps) - 1) if mode == "minkowski" else math.sqrt(eps * L0)

    def __call__(self, f0, p):
        r = self.mc.prior_rms_diff(f0, p)
        self.last = r ** 2 / (self.rms_max ** 2 / self.eps) if self.mode == "stationary" else None
        return bool(r <= self.rms_max)


class CertifiedJudge:
    """Label-free judge (RD9): pass iff a sound bound Delta on sup_box |f - f0| gives
    (sqrt(L0) + Delta)^2 <= L0 (1 + eps), i.e. Delta <= sqrt(L0) (sqrt(1 + eps) - 1).
    L0 is model metadata (e.g. training loss). Using an L0 below the true test loss only
    makes the test stricter, so the guarantee on test holds for test points inside the box."""
    kind = "certified"

    def __init__(self, mc, box, L0, eps):
        self.mc, self.box, self.eps = mc, box, eps
        self.delta_max = math.sqrt(L0) * (math.sqrt(1 + eps) - 1)

    def __call__(self, f0, p):
        return bool(self.mc.sup_diff(f0, p, self.box) <= self.delta_max)


# ------------------------------------------------------------------ search
def _key(mc, c):
    return c["key"] if "key" in c else mc.key(c)


def run_search(mc, f0, judge, propose, budget, seed, concl, state_factory, stop_on=None, audit=None, audit_X=None):
    """Generic edit loop. propose(state, rng) -> [(parent, program)]. Each tried
    candidate costs 2, an invalid program 1. Feedback: pass/fail + prior-based flips.
    stop_on: a conclusion key; the search stops at the first passing candidate that flips
    it (targeted query) and reports the budget spent then as hit_at."""
    hit_at = None
    from .strategy import Rng
    rng = Rng(seed)
    state = state_factory(f0, concl, budget)
    params = [f0]
    spent = n_prop = n_invalid = n_pass = n_err = stalls = 0
    while spent + 2 <= budget:
        state.budget_left = budget - spent
        try:
            items = list(propose(state, rng) or [])[:64]
        except Exception as e:
            n_err += 1
            spent += 2
            state.history.append({"error": f"{type(e).__name__}: {str(e)[:120]}"})
            continue
        if not items:
            stalls += 1
            spent += 2
            if stalls > 20:
                break
            continue
        for it in items:
            if spent + 2 > budget:
                break
            n_prop += 1
            parent, prog = None, None
            try:
                parent, prog = int(it[0]), it[1]
                if not 0 <= parent < len(params):
                    raise InvalidProgram("parent out of range")
                q = mc.apply(params[parent], prog, int(rng.integers(0, 2 ** 31)))
            except Exception as e:
                n_invalid += 1
                spent += 1
                state.history.append({"parent": parent, "program": prog, "valid": False, "passed": False,
                                      "flipped": [], "error": str(e)[:120]})
                continue
            spent += 2
            judge.last = None
            passed = judge(f0, q)
            flipped = []
            if passed:
                n_pass += 1
                flipped = audit.flips(mc, q, concl, audit_X) if audit is not None else mc.flips(q, concl)   # prior, or audit_X
                params.append(q)
                state.archive.append(state.view(q))
                state.broken.update(flipped)
                if stop_on is not None and stop_on in flipped and hit_at is None:
                    hit_at = spent
            state.history.append({"parent": parent, "program": prog, "valid": True, "passed": passed,
                                  "flipped": flipped, "archive_index": len(params) - 1 if passed else None,
                                  "loss_change": getattr(judge, "last", None)})
            if hit_at is not None:
                break
        if hit_at is not None:
            break
    return {"archive": params, "spent": spent, "proposals": n_prop, "invalid": n_invalid,
            "passed": n_pass, "errors": n_err, "hit_at": hit_at}


def verify_on_test(mc, f0, archive, Xt, yt, eps, box=None, sign_min_share=0.05, order_min_share=0.05, audit=None):
    """Final scoring on test (once): f0's conclusions from test data; a candidate counts
    if its test loss is within eps and it flips a test-defined conclusion."""
    L0 = float(np.mean((mc.predict(f0, Xt) - yt) ** 2))
    concl = audit.make(mc, f0, Xt) if audit is not None else mc.conclusions(f0, Xt, sign_min_share, order_min_share)
    best, n_valid, n_cand = {}, 0, len(archive) - 1
    for q in archive[1:]:
        L = float(np.mean((mc.predict(q, Xt) - yt) ** 2))
        if not (np.isfinite(L) and L <= L0 * (1 + eps)):
            continue
        n_valid += 1
        e = max(0.0, L / L0 - 1)
        for k in (audit.flips(mc, q, concl, Xt) if audit is not None else mc.flips(q, concl, Xt)):
            best[k] = min(best.get(k, 9.0), e)
    out = {"test_concl": len(concl), "test_found": len(best),
           "test_score": sum(1 - v / eps for v in best.values()) / max(len(concl), 1),
           "candidates": n_cand, "test_valid": n_valid,
           "precision": n_valid / n_cand if n_cand else float("nan"), "best_eps": best,
           "test_keys": [_key(mc, c) for c in concl]}
    if box is not None:
        lo, hi = box
        out["test_in_box"] = float(np.mean(np.all((Xt >= lo) & (Xt <= hi), axis=1)))
    return out


GENERIC_RANDOM_WALK = '''def propose(state, rng):
    """Class-independent random walk: near-identity edits from state.small_ops (supplied by
    the model-class adapter) on a uniformly chosen archive member (accepted candidates chain)."""
    out = []
    ops = list(state.small_ops)
    for _ in range(4):
        prog = []
        for _ in range(rng.integers(1, 3)):
            op = rng.choice(ops)
            name, lo, hi = state.small_ops[op]
            cmd = {"op": op}
            for arg, spec in state.ops[op].items():
                if spec[0] in ("feature", "unit"):
                    cmd[arg] = rng.integers(spec[1], spec[2] + 1)
                elif spec[0] == "units":
                    r = rng.integers(0, 3)
                    cmd[arg] = "all" if r == 0 else ("feature:" + str(rng.integers(0, state.d)) if r == 1 else [rng.integers(spec[1], spec[2] + 1)])
                elif spec[0] == "feature_or_all":
                    cmd[arg] = "all" if rng.integers(0, 4) == 0 else rng.integers(spec[1], spec[2] + 1)
                elif spec[0] == "choice":
                    cmd[arg] = rng.choice(spec[1])
            cmd[name] = rng.uniform(lo, hi)
            prog.append(cmd)
        out.append((rng.integers(0, len(state.archive)), prog))
    return out
'''


class GenericState:
    """What a strategy may read (RD6), for any model class: adapter-provided weight views,
    edit language, conclusions to audit, and pass/fail + flips history."""
    def __init__(self, mc, f0, concl, budget, audit=None):
        self.ops = mc.ops(f0)
        self.small_ops = mc.small_ops()
        self.conclusions = [_key(mc, c) for c in concl]
        self.conclusion_text = {_key(mc, c): (audit.describe(c) if audit is not None else _key(mc, c)) for c in concl}
        self.key_doc = audit.doc() if audit is not None else (
            "- top1:j = feature j has the largest importance (variance of its effect); order:a>b = importance(a) >= importance(b)\n"
            "- sign:j+ / sign:j- = monotone direction of feature j")
        self.archive = [mc.view(f0)]
        self.history = []
        self.broken = set()
        self.budget_left = budget
        self.view = mc.view
        self.d = mc.n_features(f0)
        self.target = None          # set for a targeted query: the conclusion key to flip

    def unbroken(self):
        return [c for c in self.conclusions if c not in self.broken]
