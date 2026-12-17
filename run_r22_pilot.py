"""R22 pilot (exploratory): targeted LLM search on conclusions whose reachability is known
from R21 (data-using oracle), label-free prior judge, verified on test.

Arms: llm_symbolic (symbolic view, real feature names), llm_weights (raw weights, names
x0..x5). Compared against R21's random-walk hit rate on the same conclusion.

  python3 run_r22_pilot.py --r21 <conclusions.jsonl> --protocol protocol/r21_types.json --out <dir>
      [--max_pos 8] [--max_neg 4] [--budget 80] [--k 4]
"""
import argparse, json, os, sys, time
import numpy as np
from run_nam import setup
from run_r21 import audit_for, test_flip
from wsp import core, classes, llm, llm_core, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r21", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_pos", type=int, default=8)
    ap.add_argument("--max_neg", type=int, default=4)
    ap.add_argument("--budget", type=int, default=80)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--arms", default="llm_symbolic,llm_weights")
    ap.add_argument("--model", default="deepseek-v4-flash")
    a = ap.parse_args()
    P = json.load(open(a.protocol))
    rows = [json.loads(l) for l in open(a.r21)]
    pos = [r for r in rows if r["oracle_test"] and r["on_test"]][: a.max_pos]
    rng = np.random.default_rng(0)
    negs = [r for r in rows if not r["oracle_test"] and r["on_test"] and r["family"] != "decision"]
    neg = [negs[i] for i in rng.choice(len(negs), min(a.max_neg, len(negs)), replace=False)] if negs else []
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "queries.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["bench"], r["seed"], r["key"], r["arm"]) for r in map(json.loads, open(path))}
    client = llm.OpenRouter(a.model, log_path=os.path.join(a.out, "llm_log.jsonl"))
    mc = classes.AdditiveClass(n_grid=401)
    eps = P["eps"]
    cache = {}
    for q in pos + neg:
        key = (q["bench"], q["seed"])
        if key not in cache:
            d, f0, _ = setup(P, q["bench"], P["activation"], q["seed"])
            A = audit_for(mc, f0, P, f0["W"].shape[0])
            cache[key] = (d, f0, A, A.make(mc, f0), A.make(mc, f0, d["val"][0]))
        d, f0, A, concl, concl_t = cache[key]
        Xtr, ytr = d["train"]; Xt, yt = d["val"]
        L0 = float(np.mean((mc.predict(f0, Xtr) - ytr) ** 2))
        judge = core.PriorJudge(mc, L0, eps, "stationary")
        for arm in a.arms.split(","):
            if (q["bench"], q["seed"], q["key"], arm) in done:
                continue
            view = "symbolic" if arm == "llm_symbolic" else "weights"
            names = list(data.FEATURES[q["bench"]]) if view == "symbolic" else [f"x{j}" for j in range(f0["W"].shape[0])]
            intents = []
            prop = llm_core.make_propose(client, lambda p, v=view: mc.describe(p, v), llm_core.NAM_DOC, names, a.k, eps, log=intents)

            def sf(f, c, b, target=q["key"]):
                s = core.GenericState(mc, f, c, b, A)
                s.target = target
                return s
            t0 = time.time()
            calls0 = client.calls
            try:
                res = core.run_search(mc, f0, judge, prop, a.budget, q["seed"], concl, sf, stop_on=q["key"], audit=A)
            except RuntimeError as e:
                if "quota" in str(e):
                    print("quota reached; rerun to resume", flush=True)
                    sys.exit(2)
                raise
            hit = res["hit_at"] is not None and test_flip(mc, A, f0, res["archive"][-1], q["key"], Xt, yt, eps, concl_t)
            rec = {"bench": q["bench"], "seed": q["seed"], "key": q["key"], "type": q["type"], "arm": arm,
                   "oracle_test": q["oracle_test"], "rw_hit_rate": q["rw_hit_rate"],
                   "search_hit": res["hit_at"] is not None, "hit_at": res["hit_at"], "test_hit": bool(hit),
                   "proposals": res["proposals"], "invalid": res["invalid"], "passed": res["passed"],
                   "errors": res["errors"], "llm_calls": client.calls - calls0,
                   "intent_on_target": sum(1 for x in intents if x["intent"].get("target") == q["key"]) / max(len(intents), 1),
                   "seconds": round(time.time() - t0, 1)}
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(q["bench"], q["seed"], q["key"], arm, "hit" if hit else "miss", rec["hit_at"], rec["llm_calls"], "calls", flush=True)


if __name__ == "__main__":
    main()
