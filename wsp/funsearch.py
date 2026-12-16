"""FunSearch loop for Rashomon-set search strategies (R16).

Islands of scored strategy programs; best-shot prompting (two programs from one
island, ordered by score, as propose_v0/propose_v1; the LLM writes propose_v2);
periodic reset of the weaker half of islands. Evaluation of a new program overlaps
with the next LLM call. The LLM never sees data or scores beyond each program's
overall score (RD6).
"""
import hashlib, json, os, re, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import strategy

PROMPT = '''You are improving a search strategy used to audit a trained Neural Additive Model (NAM).

Task. A NAM predicts y = sum_j g_j(x_j) + b, where each feature j has its own subnetwork
g_j(x) = sum_u V[j][u] * act_{{A[j][u]}}(W[j][u] * x + C[j][u]) with {h} hidden units and per-unit activation
A[j][u] in {acts}. The strategy edits the WEIGHTS of the reference model (or of earlier accepted
candidates) with a fixed command language, trying to produce alternative models whose loss stays within
+{eps:.0f}% of the reference (the epsilon test) but which BREAK the reference model's conclusions
(feature-importance orders "order:a>b", top feature "top1:j", monotone directions "sign:j+"/"sign:j-").
Breaking a conclusion with a smaller loss increase scores more. Data is never shown to the strategy and no
weight is ever fitted to data: the only feedback is, for each tried candidate, whether it passed the epsilon
test and which conclusions it flipped. A tried candidate costs budget whether it passes or not.

The strategy is a Python function `propose(state, rng)` returning a list of (parent_index, program) pairs.
- state.d (features), state.h (units per feature), state.activations (list of names)
- state.ops: dict op -> dict arg -> spec; spec is ("feature", lo, hi) | ("unit", lo, hi) | ("choice", [..]) | ("float", lo, hi)
- state.conclusions: list of conclusion keys of the reference; state.unbroken(): those not yet broken; state.broken: set
- state.archive: list of weight dicts {{"W","C","V" (d x h numpy arrays), "b" (float), "A" (d x h int array)}};
  index 0 is the reference model, later entries are candidates that passed the epsilon test
- state.history: list of dicts {{"parent", "program", "valid", "passed", "flipped", "archive_index"}} (may contain "error")
- state.budget_left: remaining budget (each tried candidate costs 2)
{symbolic_doc}
- rng: numpy-Generator-like: random(size=None), uniform(low, high, size=None), integers(low, high=None, size=None),
  normal(loc, scale, size=None), choice(a, size=None, replace=True, p=None), shuffle(list), permutation(n_or_list).
  np.random is not available; use rng.
- a program is a list of 1..{maxlen} commands, each a dict like {{"op": "scale_shape", "feature": 2, "factor": 0.7}}
Commands:
{ops}
Allowed: plain Python, `np` (numpy subset: array, zeros, argsort, argmax, abs, sign, sqrt, mean, sum, std, var,
max, min, clip, where, maximum, minimum, dot, outer, linalg.norm, ...), `math`. No imports, no file or network
access, no attributes starting with "_". The function is called repeatedly; keep it fast and return at most a
few dozen proposals per call. Invalid commands are rejected and still cost budget.

Below are two earlier versions with their scores (higher is better; score = mean over audited models of the
fraction of conclusions broken, weighted by 1 - loss_increase/{eps:.0f}%).

```python
{v0}
```
score of propose_v0 above: {s0:.4f}

```python
{v1}
```
score of propose_v1 above: {s1:.4f}

Write an improved version. Reply with one Python code block defining `def propose(state, rng):` and nothing else.'''


def symbolic_doc(cfg, instances):
    if not cfg.get("symbolic_view"):
        return ""
    from . import symbolic
    ex = symbolic.text(instances[0][0])
    return ("- state.symbolic(i): weights-only symbolic summary of archive member i (default 0 = reference), a list with one\n"
            "  dict per feature: {'feature', 'expr' (simplest fitted expression of g_j on x in [-3, 3]), 'fit_r2', 'amplitude'\n"
            "  (range of g_j on [-2, 2], a weights-only proxy of importance), 'slope', 'shape' ('increasing' | 'decreasing' |\n"
            "  'non-monotone'), 'activations'}. Computed from weights only, no data. Example for one reference model:\n" + ex)


def ops_text(d, h):
    spec = strategy.ops_spec(d, h)
    return "\n".join(f"- {op}: " + ", ".join(f"{a}={s}" for a, s in args.items()) for op, args in spec.items())


def rename(src, name):
    return re.sub(r"def\s+propose\s*\(", f"def {name}(", src, count=1)


def extract_code(text):
    if not text:
        return None
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = m[-1] if m else text
    return code if "def propose" in code else None


class Database:
    def __init__(self, n_islands, seed_src, seed_score, temp, rng):
        self.islands = [[{"src": seed_src, "score": seed_score, "id": "seed"}] for _ in range(n_islands)]
        self.temp, self.rng = temp, rng

    def sample(self, i):
        isl = self.islands[i]
        s = np.array([p["score"] for p in isl])
        w = np.exp((s - s.max()) / self.temp)
        w /= w.sum()
        k = min(2, len(isl))
        idx = self.rng.choice(len(isl), size=k, replace=False, p=w)
        picks = sorted((isl[j] for j in idx), key=lambda p: p["score"])
        if len(picks) == 1:
            picks = picks * 2
        return picks

    def add(self, i, prog):
        self.islands[i].append(prog)

    def best(self):
        return max((p for isl in self.islands for p in isl), key=lambda p: p["score"])

    def reset(self):
        bests = [max(p["score"] for p in isl) for isl in self.islands]
        order = np.argsort(bests)
        half = len(order) // 2
        keep = order[half:]
        for i in order[:half]:
            donor = self.islands[int(self.rng.choice(keep))]
            top = max(donor, key=lambda p: p["score"])
            self.islands[i] = [dict(top)]


def run(cfg, instances, client, out_dir, log=print):
    os.makedirs(out_dir, exist_ok=True)
    d, h = instances[0][0]["W"].shape
    rng = np.random.default_rng(cfg["seed"])
    seed_src = getattr(strategy, cfg.get("seed_strategy", "SEED_STRATEGY"))
    seed_score, det = strategy.evaluate(seed_src, instances, cfg, cfg["eval_timeout"])
    log(f"seed ({cfg.get('seed_strategy', 'SEED_STRATEGY')}) score {seed_score:.4f} {det.get('status')}")
    db = Database(cfg["islands"], seed_src, seed_score, cfg["temperature_db"], rng)
    prog_log = open(os.path.join(out_dir, "programs.jsonl"), "a")
    pool = ThreadPoolExecutor(max_workers=1)
    pending = None
    t0 = time.time()

    def finish(fut, meta):
        sc, det = fut.result()
        rec = dict(meta, score=sc, status=det.get("status"), detail=det)
        prog_log.write(json.dumps(rec) + "\n"); prog_log.flush()
        if det.get("status") == "ok":
            db.add(meta["island"], {"src": meta["src"], "score": sc, "id": meta["id"]})
        return rec

    for n in range(cfg["samples"]):
        i = n % cfg["islands"]
        v0, v1 = db.sample(i)
        prompt = PROMPT.format(symbolic_doc=symbolic_doc(cfg, instances), h=h, acts=strategy.nam.ACTS, eps=100 * cfg["eps_search"], maxlen=strategy.nam_dsl.MAX_LEN,
                               ops=ops_text(d, h), v0=rename(v0["src"], "propose_v0"), s0=v0["score"],
                               v1=rename(v1["src"], "propose_v1"), s1=v1["score"])
        text = client("You write Python search strategies. Output only one Python code block.", prompt)
        if pending is not None:
            rec = finish(*pending)
            log(f"[{n}] island {rec['island']} score {rec['score']:.4f} {rec['status']} best {db.best()['score']:.4f} t={time.time() - t0:.0f}s")
            pending = None
        code = extract_code(text)
        if code is None:
            prog_log.write(json.dumps({"n": n, "island": i, "status": "no_code", "parents": [v0["id"], v1["id"]]}) + "\n")
            continue
        pid = hashlib.sha1(code.encode()).hexdigest()[:10]
        meta = {"n": n, "island": i, "id": pid, "src": code, "parents": [v0["id"], v1["id"]]}
        pending = (pool.submit(strategy.evaluate, code, instances, cfg, cfg["eval_timeout"]), meta)
        if (n + 1) % cfg["reset_every"] == 0:
            if pending is not None:
                finish(*pending); pending = None
            db.reset()
            log(f"[{n}] reset islands; best {db.best()['score']:.4f}")
    if pending is not None:
        finish(*pending)
    json.dump({"islands": db.islands}, open(os.path.join(out_dir, "database.json"), "w"))
    return db


class MockEvoLLM:
    """Offline stand-in: returns the hand heuristic or the seed with a perturbed batch size."""
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.calls = self.failures = self.prompt_tokens = self.completion_tokens = 0

    def __call__(self, system, user):
        self.calls += 1
        base = strategy.HAND_HEURISTIC if self.rng.random() < 0.5 else strategy.SEED_STRATEGY
        k = int(self.rng.integers(2, 9))
        return "```python\n" + base.replace("range(4)", f"range({k})") + "\n```"
