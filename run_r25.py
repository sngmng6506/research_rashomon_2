"""R25: attribution test. Is the gain of the math-hinted LLM proposer due to the LLM, or
to the information it is given? valid/test setting, min-loss objective (cap +30%).

  python3 run_r25.py targets   --protocol protocol/r25_attribution.json --out results/r25
  python3 run_r25.py baselines --protocol ... --out results/r25          # non-LLM arms
  python3 run_r25.py llm --arm opus_math --rep 0 --client file --io /tmp/r25_io ...   # sub-agent driven
  python3 run_r25.py llm --arm ds_math --rep 0 --client api ...           # GBCloud deepseek (env LLM_*)
  python3 run_r25.py score --protocol ... --out results/r25

Feature names are masked (x0..x5) in every LLM arm unless the arm name ends in "_named".
"""
import argparse, json, os, pickle, sys
import numpy as np
from run_nam import setup
from run_r21 import audit_for
from run_r23_agent import FileLLM, Pending
from wsp import core, classes, llm, llm_core, data, math_hints, baselines as B
from wsp.strategy import compile_strategy


def models(P, cache):
    os.makedirs(cache, exist_ok=True)
    for bench, seed in P["models"]:
        path = os.path.join(cache, f"{bench}_{seed}.pkl")
        if not os.path.exists(path):
            d, f0, _ = setup(P, bench, P["activation"], seed)
            pickle.dump((d, f0), open(path, "wb"))
        yield bench, seed, pickle.load(open(path, "rb"))


def select_targets(concl, rule):
    """Deterministic, test-blind: smallest-margin conclusions per family as declared."""
    out = []
    for fam, types, k in rule:
        cs = sorted([c for c in concl if c["family"] == fam and c["type"] in types], key=lambda c: c["margin"])
        out += cs[:k]
    return out


def tid(bench, seed, key):
    return f"{bench}_{seed}_{key.replace(':', '').replace('>', 'gt').replace('+', 'p').replace('-', 'm')}"


def test_check(mc, A, f0, q, key, Xt, yt):
    Lt0 = float(np.mean((mc.predict(f0, Xt) - yt) ** 2))
    te = float(np.mean((mc.predict(q, Xt) - yt) ** 2)) / Lt0 - 1
    ct = [c for c in A.make(mc, f0, Xt) if c["key"] == key]
    return te, bool(ct) and key in A.flips(mc, q, ct, Xt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--protocol", default="protocol/r25_attribution.json")
    ap.add_argument("--out", default="results/r25")
    ap.add_argument("--arm", default="opus_math")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--client", default="file")
    ap.add_argument("--io", default="/tmp/r25_io")
    ap.add_argument("--only", default=None, help="comma list of target ids")
    a = ap.parse_args()
    P = json.load(open(a.protocol))
    os.makedirs(a.out, exist_ok=True)
    mc = classes.AdditiveClass(n_grid=401)
    cap, budget = P["cap"], P["budget_passes"]
    T = []
    for bench, seed, (d, f0) in models(P, os.path.join(a.out, "f0")):
        Xv, yv = d["search"]
        A = audit_for(mc, f0, P, f0["W"].shape[0])
        concl = A.make(mc, f0, Xv)
        for c in select_targets(concl, P["target_rule"]):
            T.append((bench, seed, d, f0, A, concl, c))
    if a.only:
        keep = set(a.only.split(","))
        T = [t for t in T if tid(t[0], t[1], t[6]["key"]) in keep]

    if a.cmd == "targets":
        rows = [{"id": tid(b, s, c["key"]), "family": c["family"], "type": c["type"], "margin": c["margin"]} for b, s, _, _, _, _, c in T]
        json.dump(rows, open(os.path.join(a.out, "targets.json"), "w"), indent=1)
        print(len(rows), "targets"); [print(r) for r in rows]
        return

    if a.cmd == "baselines":
        path = os.path.join(a.out, "baselines.jsonl")
        done = {(r["id"], r["arm"], r["rep"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        rw = compile_strategy(core.GENERIC_RANDOM_WALK)
        for b, s, d, f0, A, concl, c in T:
            Xv, yv = d["search"]; Xt, yt = d["val"]
            i = tid(b, s, c["key"])
            jobs = [("planner", 0), ("head_exact", 0)] + [("proxy_es", r) for r in range(P["es_reps"])] + \
                   [("rw36", r) for r in range(P["rw_reps"])] + [("rw400", r) for r in range(P["rw_reps"])]
            for arm, rep in jobs:
                if (i, arm, rep) in done:
                    continue
                rec = {"id": i, "arm": arm, "rep": rep, "valid_eps": None}
                if arm == "head_exact":
                    rec["valid_eps"] = B.head_exact(f0, A, c, Xv, yv, cap)
                    rec["note"] = "exact within head class; refits output layer on validation"
                elif arm in ("planner", "proxy_es"):
                    ev = B.Evaluator(mc, f0, A, c, Xv, yv, budget)
                    info = B.analytic_planner(ev) if arm == "planner" else B.proxy_es(ev, seed=rep)
                    rec.update(info)
                    if ev.best is not None and ev.best[0] <= cap:
                        rec["valid_eps"], rec["spent_at"] = ev.best[0], ev.best[2]
                        rec["test_eps"], rec["test_flip"] = test_check(mc, A, f0, ev.best[1], c["key"], Xt, yt)
                else:
                    bud = budget if arm == "rw36" else 400
                    judge = core.LabeledJudge(mc, f0, Xv, yv, cap)
                    hist = []
                    def sf(f, cc, bb):
                        st = core.GenericState(mc, f, cc, bb, A); hist.append(st); return st
                    res = core.run_search(mc, f0, judge, rw, bud, 7919 * rep + s, concl, sf, audit=A, audit_X=Xv)
                    best = None
                    for h in hist[0].history:
                        if h.get("passed") and c["key"] in h["flipped"] and (best is None or h["loss_change"] < best[0]):
                            best = (h["loss_change"], h["archive_index"])
                    if best:
                        rec["valid_eps"] = best[0]
                        rec["test_eps"], rec["test_flip"] = test_check(mc, A, f0, res["archive"][best[1]], c["key"], Xt, yt)
                with open(path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            print("baselines done", i, flush=True)
        return

    if a.cmd == "llm":
        path = os.path.join(a.out, "llm.jsonl")
        done = {(r["id"], r["arm"], r["rep"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        os.makedirs(a.io, exist_ok=True)
        api = None
        pending = []
        for b, s, d, f0, A, concl, c in T:
            Xv, yv = d["search"]; Xt, yt = d["val"]
            i = tid(b, s, c["key"])
            if (i, a.arm, a.rep) in done:
                continue
            named = a.arm.endswith("_named")
            names = list(data.FEATURES[b]) if named else [f"x{j}" for j in range(f0["W"].shape[0])]
            use_math = "_math" in a.arm
            if a.client == "file":
                client = FileLLM(a.io, f"{a.arm}_r{a.rep}_{i}", P["llm_calls"])
            else:
                api = api or llm.OpenRouter(P["api_model"], log_path=os.path.join(a.out, f"api_{a.arm}.jsonl"))
                client = api
            extra = math_hints.target_math(mc, A, c, Xv) if use_math else None
            prop = llm_core.make_propose(client, lambda p: mc.describe(p, "symbolic"), llm_core.NAM_DOC,
                                         names, P["llm_k"], cap, objective="min", extra=extra)
            judge = core.LabeledJudge(mc, f0, Xv, yv, cap)
            hist = []
            def sf(f, cc, bb, target=c["key"]):
                st = core.GenericState(mc, f, cc, bb, A); st.target = target; hist.append(st); return st
            calls0 = getattr(client, "calls", 0)
            try:
                res = core.run_search(mc, f0, judge, prop, budget, s + 1000 * a.rep, concl, sf, audit=A, audit_X=Xv)
            except Pending as e:
                pending.append(str(e) + ".prompt.txt"); continue
            except RuntimeError as e:
                if "quota" in str(e):
                    print("quota reached; rerun to resume"); sys.exit(2)
                raise
            best = None
            for h in hist[0].history:
                if h.get("passed") and c["key"] in h["flipped"] and (best is None or h["loss_change"] < best[0]):
                    best = (h["loss_change"], h["archive_index"])
            rec = {"id": i, "arm": a.arm, "rep": a.rep, "valid_eps": None, "proposals": res["proposals"],
                   "invalid": res["invalid"], "passed": res["passed"], "calls": getattr(client, "calls", 0) - calls0}
            if best:
                rec["valid_eps"] = best[0]
                rec["test_eps"], rec["test_flip"] = test_check(mc, A, f0, res["archive"][best[1]], c["key"], Xt, yt)
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print("DONE", i, rec["valid_eps"], flush=True)
        for p in pending:
            print("PENDING", p)
        return


if __name__ == "__main__":
    main()
