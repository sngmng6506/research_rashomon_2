"""R24 (exploratory): does target-specific math help the LLM proposer? valid/test setting.

Objective: for a target conclusion, find the alternative with the smallest loss increase
on the auditor's validation split that breaks it (cap +30%). Proposer: a fresh context-free
sub-agent per round (file-driven, as R23). Arms:
  sym   : symbolic view, conclusions, loss-increase feedback
  math  : sym + target-specific quantities and exact effects of each edit (wsp/math_hints.py)
Conclusions are computed on validation inputs; the best candidate is verified once on test.

  python3 run_r24_agent.py --out results/r24_agent [--io /tmp/r24_io]
"""
import argparse, json, os, pickle
import numpy as np
from run_nam import setup
from run_r21 import audit_for
from run_r23_agent import FileLLM, Pending
from wsp import core, classes, llm_core, data, math_hints

TARGETS = [("triple", 302, "dec:8+"), ("nonlinear", 300, "dec:0-"), ("triple", 301, "dec:5-"),
           ("nonlinear", 301, "order:2>4"), ("linear", 300, "order:2>0"), ("nonlinear", 301, "thr:0")]
CAP, K, MAX_CALLS = 0.30, 6, 3


def load(P, bench, seed, cache):
    path = os.path.join(cache, f"{bench}_{seed}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    d, f0, _ = setup(P, bench, P["activation"], seed)
    pickle.dump((d, f0), open(path, "wb"))
    return d, f0


def best_flip(res, target):
    best = None
    for h in res["history"]:
        if h.get("passed") and target in h["flipped"]:
            if best is None or h["loss_change"] < best[0]:
                best = (h["loss_change"], h["archive_index"])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--io", default="/tmp/r24_io")
    ap.add_argument("--protocol", default="protocol/r21_types.json")
    ap.add_argument("--cache", default="results/r23_agent/f0")
    a = ap.parse_args()
    P = json.load(open(a.protocol))
    os.makedirs(a.io, exist_ok=True); os.makedirs(a.out, exist_ok=True); os.makedirs(a.cache, exist_ok=True)
    mc = classes.AdditiveClass(n_grid=401)
    results, pending = [], []
    for bench, seed, key in TARGETS:
        d, f0 = load(P, bench, seed, a.cache)
        Xv, yv = d["search"]; Xt, yt = d["val"]          # validation (search) and test splits
        A = audit_for(mc, f0, P, f0["W"].shape[0])
        concl = A.make(mc, f0, Xv)
        cs = [c for c in concl if c["key"] == key]
        if not cs:
            results.append({"target": f"{bench}_{seed}_{key}", "status": "not a validation conclusion"}); continue
        tc = cs[0]
        judge = core.LabeledJudge(mc, f0, Xv, yv, CAP)
        for arm in ("sym", "math"):
            qid = f"{arm}_{bench}_{seed}_{key.replace(':', '').replace('>', 'gt').replace('+', 'p').replace('-', 'm')}"
            client = FileLLM(a.io, qid, MAX_CALLS)
            extra = math_hints.target_math(mc, A, tc, Xv) if arm == "math" else None
            prop = llm_core.make_propose(client, lambda p: mc.describe(p, "symbolic"), llm_core.NAM_DOC,
                                         list(data.FEATURES[bench]), K, CAP, objective="min", extra=extra)
            hist = []

            def sf(f, c, b, target=key):
                s = core.GenericState(mc, f, c, b, A)
                s.target = target
                hist.append(s)
                return s
            try:
                res = core.run_search(mc, f0, judge, prop, K * 2 * MAX_CALLS, seed, concl, sf, audit=A, audit_X=Xv)
            except Pending as e:
                pending.append(str(e) + ".prompt.txt"); continue
            res["history"] = hist[0].history
            b = best_flip(res, key)
            rec = {"target": f"{bench}_{seed}_{key}", "arm": arm, "calls": client.calls, "proposals": res["proposals"],
                   "invalid": res["invalid"], "passed": res["passed"],
                   "valid_eps": None if b is None else b[0]}
            if b is not None:
                q = res["archive"][b[1]]
                Lt0 = float(np.mean((mc.predict(f0, Xt) - yt) ** 2))
                rec["test_eps"] = float(np.mean((mc.predict(q, Xt) - yt) ** 2)) / Lt0 - 1
                ct = [c for c in A.make(mc, f0, Xt) if c["key"] == key]
                rec["test_flip"] = bool(ct) and key in A.flips(mc, q, ct, Xt)
            results.append(rec)
    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    for r in results:
        print("DONE", r)
    for p in pending:
        print("PENDING", p)


if __name__ == "__main__":
    main()
