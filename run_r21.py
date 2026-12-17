"""R21: Rashomon robustness audit by conclusion type (RD11), no LLM.

For each reference NAM: f0's conclusions of every declared type under the prior; for each
conclusion
  oracle  : data-using existence check (wsp/oracle.py, affine reshaping), verified on test
  rw      : label-free random walk (prior judge, stationary), n_rw untargeted runs; a
            conclusion counts as hit in a run if a candidate valid on test flips it on test
Output: one JSON line per conclusion.

  python3 run_r21.py --protocol protocol/r21_types.json --out results/r21
"""
import argparse, json, os, time
import numpy as np
from run_nam import setup
from wsp import core, classes, conclusions as C, oracle
from wsp.strategy import compile_strategy


def audit_for(mc, f0, P, d):
    rng = np.random.default_rng(P["decision_seed"])
    Z = rng.normal(size=(P["decision_points"], d))
    tau = float(np.median(mc.predict(f0, np.random.default_rng(2).normal(size=(4000, d)))))
    return C.AuditSet([C.Importance(), C.Direction(), C.Shape(), C.Decision(Z, tau)])


def test_flip(mc, A, f0, q, key, Xt, yt, eps, concl_t):
    Lt0 = float(np.mean((mc.predict(f0, Xt) - yt) ** 2))
    Lt = float(np.mean((mc.predict(q, Xt) - yt) ** 2))
    if not Lt <= Lt0 * (1 + eps):
        return False
    c = [c for c in concl_t if c["key"] == key]
    return bool(c) and key in A.flips(mc, q, c, Xt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = json.load(open(a.protocol))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "conclusions.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["bench"], r["seed"]) for r in map(json.loads, open(path))}
    mc = classes.AdditiveClass(n_grid=401)
    eps = P["eps"]
    rw = compile_strategy(core.GENERIC_RANDOM_WALK)
    for bench in P["benchmarks"]:
        for seed in P["seeds"]:
            if (bench, seed) in done:
                continue
            t0 = time.time()
            d, f0, _ = setup(P, bench, P["activation"], seed)
            Xtr, ytr = d["train"]; Xs, ys = d["search"]; Xt, yt = d["val"]
            nf = f0["W"].shape[0]
            A = audit_for(mc, f0, P, nf)
            concl = A.make(mc, f0)
            concl_t = A.make(mc, f0, Xt)
            test_keys = {c["key"] for c in concl_t}
            L0 = float(np.mean((mc.predict(f0, Xtr) - ytr) ** 2))
            judge = core.PriorJudge(mc, L0, eps, "stationary")
            sf = lambda f, c, b: core.GenericState(mc, f, c, b, A)
            rw_hits = {c["key"]: 0 for c in concl}
            for r in range(P["n_rw"]):
                res = core.run_search(mc, f0, judge, rw, P["budget_passes"], 104729 * r + seed, concl, sf, audit=A)
                v = core.verify_on_test(mc, f0, res["archive"], Xt, yt, eps, audit=A)
                for k in v["best_eps"]:
                    if k in rw_hits:
                        rw_hits[k] += 1
            with open(path, "a") as fh:
                for c in concl:
                    o = oracle.search(mc, f0, A, c, Xs, ys, eps, evals=P["oracle_evals"], seed=seed)
                    o_hit = o["found"] and test_flip(mc, A, f0, o["model"], c["key"], Xt, yt, eps, concl_t)
                    rec = {"bench": bench, "seed": seed, "key": c["key"], "family": c["family"], "type": c["type"],
                           "margin": c["margin"], "on_test": c["key"] in test_keys,
                           "oracle_search": bool(o["found"]), "oracle_test": bool(o_hit), "oracle_evals": o["evals"],
                           "rw_hit_rate": rw_hits[c["key"]] / P["n_rw"]}
                    fh.write(json.dumps(rec) + "\n")
            print(bench, seed, len(concl), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
