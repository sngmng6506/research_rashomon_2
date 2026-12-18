"""R16: run an LLM-written (or human-written) search strategy safely.

A strategy is Python source defining
    def propose(state, rng): -> list of (parent_index, program)
It runs inside a child process with CPU/memory limits, a restricted namespace and an
AST check. RD6: the strategy sees weights, conclusions to audit, the DSL and, per
tried candidate, only pass/fail of the epsilon test and the flipped conclusions.
No data statistics or loss values reach it. RD5: no repair; data is never fitted.
"""
import ast, math, multiprocessing as mp, time, types, traceback
try:
    import resource      # POSIX only; sandboxed strategies need fork, Rng/State work without it
except ImportError:
    resource = None
import numpy as np
from . import nam, nam_dsl

FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
                   "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help",
                   "memoryview", "type", "object", "super", "classmethod", "staticmethod", "property"}
FORBIDDEN_ATTRS = {"tofile", "dump", "dumps", "ctypes", "load", "save", "savez", "fromfile",
                   "loadtxt", "savetxt", "memmap", "lib", "f_globals", "gi_frame",
                   "format", "format_map", "mro", "subclasses"}
SAFE_BUILTINS = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                 for k in ["range", "len", "min", "max", "abs", "sum", "sorted", "enumerate", "zip",
                           "list", "dict", "set", "tuple", "float", "int", "bool", "round", "any",
                           "all", "reversed", "isinstance", "map", "filter", "str", "Exception",
                           "ValueError", "KeyError", "IndexError", "print"]}
NP_FUNCS = ["array", "zeros", "ones", "full", "arange", "linspace", "argsort", "argmax", "argmin",
            "abs", "sign", "sqrt", "exp", "log", "mean", "sum", "std", "var", "max", "min", "clip",
            "where", "maximum", "minimum", "dot", "outer", "round", "floor", "ceil", "isfinite",
            "unique", "concatenate", "stack", "flatnonzero", "count_nonzero", "median", "cumsum",
            "tanh", "inf", "pi", "nan", "isnan", "allclose", "corrcoef", "cov", "linalg", "random",
            "log1p", "expm1", "prod", "any", "all", "nonzero", "sort", "repeat", "tile", "percentile",
            "quantile", "average", "hypot", "power", "square", "ravel", "argwhere", "diag", "eye", "isclose", "float64", "int64"]


class StrategyRejected(ValueError):
    pass


def check_source(src):
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        raise StrategyRejected(f"syntax error: {e}")
    has_propose = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise StrategyRejected("imports are not allowed")
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.Lambda)) and isinstance(node, (ast.Global,)):
            raise StrategyRejected("global statements are not allowed")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise StrategyRejected(f"forbidden name {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS):
            raise StrategyRejected(f"forbidden attribute {node.attr}")
        if isinstance(node, ast.FunctionDef) and node.name == "propose":
            has_propose = True
    if not has_propose:
        raise StrategyRejected("no function named propose")
    return tree


def _np_proxy():
    ns = types.SimpleNamespace()
    for f in NP_FUNCS:
        if f == "linalg":
            ns.linalg = types.SimpleNamespace(norm=np.linalg.norm)
        elif f == "random":
            ns.random = types.SimpleNamespace()   # use the rng argument instead
        else:
            setattr(ns, f, getattr(np, f))
    return ns


def compile_strategy(src):
    check_source(src)
    g = {"__builtins__": SAFE_BUILTINS, "np": _np_proxy(), "math": math}
    exec(compile(src, "<strategy>", "exec"), g)
    if not callable(g.get("propose")):
        raise StrategyRejected("propose is not callable")
    return g["propose"]


class Rng:
    """RNG facade handed to strategies; mirrors the common numpy Generator API
    (random, uniform, integers, choice with size/replace/p, normal, shuffle, permutation)."""
    def __init__(self, seed):
        self._r = np.random.default_rng(seed)

    def random(self, size=None):
        v = self._r.random(size)
        return float(v) if size is None else v

    def uniform(self, low=0.0, high=1.0, size=None):
        v = self._r.uniform(low, high, size)
        return float(v) if size is None else v

    def integers(self, low, high=None, size=None, endpoint=False):
        v = self._r.integers(low, high, size, endpoint=endpoint)
        return int(v) if size is None else v

    def normal(self, loc=0.0, scale=1.0, size=None):
        v = self._r.normal(loc, scale, size)
        return float(v) if size is None else v

    def choice(self, a, size=None, replace=True, p=None):
        seq = list(range(a)) if isinstance(a, (int, np.integer)) else list(a)
        idx = self._r.choice(len(seq), size=size, replace=replace, p=p)
        if size is None:
            return seq[int(idx)]
        return [seq[int(i)] for i in np.ravel(idx)]

    def shuffle(self, x):
        perm = self._r.permutation(len(x))
        items = [x[int(i)] for i in perm]
        for i, it in enumerate(items):
            x[i] = it

    def permutation(self, x):
        if isinstance(x, (int, np.integer)):
            return [int(i) for i in self._r.permutation(x)]
        return [x[int(i)] for i in self._r.permutation(len(x))]


class State:
    """What a strategy may read (RD6). Weights are copies; history holds only test outcomes."""
    def __init__(self, f0, concl, budget_left, ops):
        self.d, self.h = f0["W"].shape
        self.activations = list(nam.ACTS)
        self.ops = ops
        self.conclusions = [nam.key(c) for c in concl]
        self.archive = [_weights(f0)]          # index 0 = reference model, members are passed candidates
        self.history = []                      # dicts: parent, program, valid, passed, flipped
        self.broken = set()
        self.budget_left = budget_left

    def unbroken(self):
        return [c for c in self.conclusions if c not in self.broken]

    def symbolic(self, i=0):
        """RD7: weights-only symbolic summary of archive member i, one dict per feature:
        expr, fit_r2, amplitude (range of g_j on [-2, 2]), slope, shape, activations."""
        cache = self.__dict__.setdefault("_sym_cache", {})
        if i not in cache:
            from . import symbolic as _sym
            m = self.archive[i]
            cache[i] = _sym.describe({"W": m["W"], "C": m["C"], "V": m["V"], "b": m["b"], "A": m["A"]})
        return [dict(x) for x in cache[i]]


def _weights(p):
    return {"W": p["W"].copy(), "C": p["C"].copy(), "V": p["V"].copy(), "b": float(p["b"]),
            "A": p["A"].copy()}


def ops_spec(d, h):
    out = {}
    for op, spec in nam_dsl.OPS.items():
        out[op] = {a: (("feature", 0, d - 1) if s[0] == "feature" else ("unit", 0, h - 1) if s[0] == "unit"
                       else ("choice", list(s[1])) if s[0] == "choice" else ("float", s[1], s[2]))
                   for a, s in spec.items()}
    return out


def run_instance(propose, f0, data, act, cfg, seed):
    """Skeleton (fixed): ask the strategy for proposals, apply edits, test on the search
    split (read-only), feed back pass/fail and flips. Returns found conclusions with eps."""
    Xs, ys = data["search"]
    L0 = nam.mse(f0, Xs, ys, act)
    cap = L0 * (1 + cfg["eps_search"])
    concl = nam.conclusions(f0, Xs, act, cfg["sign_min_share"], cfg.get("order_min_share", 0.0))
    budget = cfg["budget_passes"]
    state = State(f0, concl, budget, ops_spec(*f0["W"].shape))
    params = [f0]
    rng = Rng(seed)
    best = {}
    spent = n_prop = n_invalid = n_pass = n_err = 0
    stalls = 0
    while spent + 2 <= budget:
        state.budget_left = budget - spent
        try:
            items = propose(state, rng)
            items = list(items)[:64] if items is not None else []
        except Exception as e:
            n_err += 1
            state.history.append({"error": f"{type(e).__name__}: {str(e)[:120]}"})
            spent += 2          # a crashing call still costs budget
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
            try:
                parent, prog = int(it[0]), it[1]
                if not 0 <= parent < len(params):
                    raise nam_dsl.InvalidProgram("parent out of range")
                q = nam_dsl.apply(params[parent], prog, int(rng.integers(0, 2 ** 31)))
            except Exception as e:
                n_invalid += 1
                spent += 1
                state.history.append({"parent": None, "program": None, "valid": False,
                                      "passed": False, "flipped": [], "error": str(e)[:120]})
                continue
            spent += 2
            L = nam.mse(q, Xs, ys, act)
            passed = bool(np.isfinite(L) and L <= cap)
            flipped = []
            if passed:
                n_pass += 1
                I, s = nam.importance(q, Xs, act), nam.direction(q, Xs, act)
                flipped = [nam.key(c) for c in concl if not nam.holds(c, I, s)]
                e = max(0.0, L / L0 - 1)
                for k in flipped:
                    if k not in best or e < best[k][0]:
                        best[k] = (e, prog, parent)
                params.append(q)
                state.archive.append(_weights(q))
                state.broken.update(flipped)
            state.history.append({"parent": parent, "program": prog, "valid": True,
                                  "passed": passed, "flipped": flipped,
                                  "archive_index": len(params) - 1 if passed else None})
    return {"concl": [nam.key(c) for c in concl], "best": {k: v[0] for k, v in best.items()},
            "programs": {k: v[1] for k, v in best.items()}, "spent": spent, "proposals": n_prop,
            "invalid": n_invalid, "passed": n_pass, "errors": n_err, "archive": params}


def final_metrics(res, f0, data, act, cfg):
    """Final scoring on the TEST split (RD5): f0's conclusions and loss are recomputed on
    test; a counterexample counts only if it passes the epsilon test on test and flips a
    test-defined conclusion. The search never saw this split."""
    Xt, yt = data[cfg.get("test_split", "val")]
    L0 = nam.mse(f0, Xt, yt, act)
    concl = nam.conclusions(f0, Xt, act, cfg["sign_min_share"], cfg.get("order_min_share", 0.0))
    best = {}
    n_valid = 0
    for q in res["archive"][1:]:
        L = nam.mse(q, Xt, yt, act)
        if not (np.isfinite(L) and L <= L0 * (1 + cfg["eps_search"])):
            continue
        n_valid += 1
        I, s = nam.importance(q, Xt, act), nam.direction(q, Xt, act)
        e = max(0.0, L / L0 - 1)
        for c in concl:
            if not nam.holds(c, I, s):
                k = nam.key(c)
                best[k] = min(best.get(k, 9.0), e)
    score = sum(1 - v / cfg["eps_search"] for v in best.values()) / len(concl) if concl else 0.0
    return {"test_score": score, "test_found": len(best), "test_concl": len(concl),
            "test_valid_members": n_valid, "search_passed": res["passed"], "best_eps": best}


def score_instance(res, eps_cap):
    if not res["concl"]:
        return 0.0
    return sum(1 - res["best"][k] / eps_cap for k in res["best"]) / len(res["concl"])


def _child(src, instances, cfg, q, cpu_s, mem_mb, final=False):
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 2 ** 20, mem_mb * 2 ** 20))
        propose = compile_strategy(src)
        out = []
        for (f0, data, act, seed) in instances:
            r = run_instance(propose, f0, data, act, cfg, seed)
            if final:
                r["final"] = final_metrics(r, f0, data, act, cfg)
            r.pop("archive")
            out.append(r)
        q.put(("ok", out))
    except StrategyRejected as e:
        q.put(("rejected", str(e)))
    except BaseException as e:
        q.put(("error", f"{type(e).__name__}: {str(e)[:200]} {traceback.format_exc()[-300:]}"))


def evaluate_final(src, instances, cfg, timeout_s=1800):
    """Frozen-strategy evaluation with test-split scoring; returns per-instance records."""
    check_source(src)
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_child, args=(src, instances, cfg, q, timeout_s, 4096, True))
    p.start()
    status, payload = q.get(timeout=timeout_s + 30)
    p.join(5)
    if status != "ok":
        raise RuntimeError(f"{status}: {payload}")
    return payload


def evaluate(src, instances, cfg, timeout_s=300, cpu_s=280, mem_mb=2048):
    """Score a strategy on instances in a sandboxed child. Returns (score, detail)."""
    try:
        check_source(src)
    except StrategyRejected as e:
        return 0.0, {"status": "rejected", "reason": str(e)}
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_child, args=(src, instances, cfg, q, cpu_s, mem_mb))
    t0 = time.time()
    p.start()
    try:
        status, payload = q.get(timeout=timeout_s)
    except Exception:
        p.kill()
        return 0.0, {"status": "timeout"}
    p.join(5)
    if status != "ok":
        return 0.0, {"status": status, "reason": payload}
    scores = [score_instance(r, cfg["eps_search"]) for r in payload]
    return float(np.mean(scores)), {"status": "ok", "scores": scores, "wall": round(time.time() - t0, 1),
                                    "found": [len(r["best"]) for r in payload],
                                    "n_concl": [len(r["concl"]) for r in payload],
                                    "passed": [r["passed"] for r in payload],
                                    "proposals": [r["proposals"] for r in payload],
                                    "invalid": [r["invalid"] for r in payload],
                                    "errors": [r["errors"] for r in payload]}


SEED_STRATEGY = '''def propose(state, rng):
    """Seed: random programs from random archive members (Random-DSL)."""
    ops = list(state.ops)
    out = []
    for _ in range(4):
        prog = []
        for _ in range(rng.integers(1, 4)):
            op = rng.choice(ops)
            cmd = {"op": op}
            for arg, spec in state.ops[op].items():
                if spec[0] in ("feature", "unit"):
                    cmd[arg] = rng.integers(spec[1], spec[2] + 1)
                elif spec[0] == "choice":
                    cmd[arg] = rng.choice(spec[1])
                else:
                    cmd[arg] = rng.uniform(spec[1], spec[2])
            prog.append(cmd)
        out.append((rng.integers(0, len(state.archive)), prog))
    return out
'''


HAND_HEURISTIC = '''def propose(state, rng):
    """Hand-designed, weights-only heuristic (written before any test result).
    For an unbroken order/top1 conclusion a>b: shrink feature a's shape and enlarge b's
    by the reciprocal factor, plus a small bias nudge. For an unbroken sign conclusion:
    flip the feature and halve its magnitude. Factors are drawn from a fixed grid."""
    out = []
    todo = state.unbroken() or state.conclusions
    for _ in range(4):
        c = rng.choice(todo)
        f = rng.choice([0.9, 0.8, 0.7, 0.6, 0.5])
        if c.startswith("order:"):
            a, b = c[6:].split(">")
            a, b = int(a), int(b)
            prog = [{"op": "scale_shape", "feature": a, "factor": f},
                    {"op": "scale_shape", "feature": b, "factor": min(2.0, 1.0 / f)}]
        elif c.startswith("top1:"):
            a = int(c[5:])
            others = [j for j in range(state.d) if j != a]
            b = rng.choice(others)
            prog = [{"op": "scale_shape", "feature": a, "factor": f},
                    {"op": "scale_shape", "feature": b, "factor": min(2.0, 1.0 / f)}]
        else:
            j = int(c[5:-1])
            prog = [{"op": "flip", "feature": j}, {"op": "scale_shape", "feature": j, "factor": rng.choice([0.5, 0.3, 0.1])}]
        if rng.random() < 0.5:
            prog.append({"op": "shift_bias", "delta": rng.uniform(-0.2, 0.2)})
        out.append((0, prog))
    return out
'''


QD_STRATEGY = '''def propose(state, rng):
    """Same-condition QD baseline (RD6: weights only). Descriptor of a model = normalized
    per-feature output norms sum_u |V[j,u]|; parent chosen by novelty tournament (mean L1
    distance to the 5 nearest archive members); random program as in the seed."""
    arch = state.archive
    desc = []
    for m in arch:
        v = np.sum(np.abs(m["V"]), axis=1)
        desc.append(v / (np.sum(v) + 1e-12))
    out = []
    ops = list(state.ops)
    for _ in range(4):
        if len(arch) == 1:
            parent = 0
        else:
            cand = [rng.integers(0, len(arch)) for _ in range(min(4, len(arch)))]
            best_c, best_n = cand[0], -1.0
            for c in cand:
                dists = sorted(float(np.sum(np.abs(desc[c] - desc[o]))) for o in range(len(arch)) if o != c)
                nov = sum(dists[:5]) / len(dists[:5])
                if nov > best_n:
                    best_c, best_n = c, nov
            parent = best_c
        prog = []
        for _ in range(rng.integers(1, 4)):
            op = rng.choice(ops)
            cmd = {"op": op}
            for arg, spec in state.ops[op].items():
                if spec[0] in ("feature", "unit"):
                    cmd[arg] = rng.integers(spec[1], spec[2] + 1)
                elif spec[0] == "choice":
                    cmd[arg] = rng.choice(spec[1])
                else:
                    cmd[arg] = rng.uniform(spec[1], spec[2])
            prog.append(cmd)
        out.append((parent, prog))
    return out
'''


RANDOM_WALK = '''def propose(state, rng):
    """Same-condition control for R16 (written before its results were seen): a random
    walk inside the Rashomon set. Small random edits (parameters drawn near identity)
    applied to a uniformly chosen archive member, so accepted candidates are chained.
    Uses no conclusion targeting and no history beyond the archive itself."""
    out = []
    small = {"scale_shape": ("factor", 0.85, 1.15), "smooth": ("factor", 0.85, 1.0),
             "sharpen": ("factor", 1.0, 1.15), "perturb_shape": ("sigma", 0.0, 0.15),
             "scale_unit_input": ("factor", 0.85, 1.15), "shift_unit": ("delta", -0.2, 0.2),
             "scale_unit_output": ("factor", 0.85, 1.15), "shift_bias": ("delta", -0.05, 0.05)}
    ops = list(small)
    for _ in range(4):
        prog = []
        for _ in range(rng.integers(1, 3)):
            op = rng.choice(ops)
            cmd = {"op": op}
            for arg, spec in state.ops[op].items():
                if spec[0] == "feature":
                    cmd[arg] = rng.integers(0, state.d)
                elif spec[0] == "unit":
                    cmd[arg] = rng.integers(0, state.h)
            name, lo, hi = small[op]
            cmd[name] = rng.uniform(lo, hi)
            prog.append(cmd)
        out.append((rng.integers(0, len(state.archive)), prog))
    return out
'''
