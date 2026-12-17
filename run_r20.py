"""R20: targeted queries for H2 (coordinated edits) and H4 (no data), RD10.

For each reference NAM and each target conclusion, an arm searches until a candidate that
passes the search judge flips the target, or the budget runs out. A hit counts only if the
candidate also passes on test (loss within eps) and flips the target as computed on test.

Arms: rw (generic random walk, n_rw repeats per query, hit rate = mean), llm_symbolic,
llm_weights. Conditions: "nodata" (label-free prior judge) and "data" (labeled judge on
the search split). LLM arms need LLM_BASE_URL / LLM_API_KEY; results are appended per
query so the run resumes after a quota stop.

  python3 run_r20.py --protocol protocol/r20_targeted.json --out results/r20 [--arms rw] [--mock]
"""
import argparse, json, os, sys, time
import numpy as np
from run_nam import setup
from wsp import core, classes, llm, llm_core
from wsp.strategy import compile_strategy


def queries(mc, f0, n_targets):
    concl = mc.conclusions(f0)
    I = mc.importance(f0)
    top = int(np.argmax(I))
    keys = [mc.key(c) for c in concl]
    # targets: top1, then orders between the top feature and others (closest importance first)
    orders = sorted((c for c in concl if c["type"] == "order" and top in (c["hi"], c["lo"])),
                    key=lambda c: abs(I[c["hi"]] - I[c["lo"]]))
    tg = [mc.key(concl[0])] + [mc.key(c) for c in orders]
    seen = []
    for t in tg:
        if t not in seen:
            seen.append(t)
    return concl, seen[:n_targets]


def single_edit_reachable(mc, f0, judge, concl, target, factors=np.linspace(0.5, 1.5, 41)):
    """True if one scale_shape on one feature (or one shift_bias-free edit) passes the
    judge and flips the target. Targets that are not reachable this way need coordinated
    edits (H2's stratum)."""
    c = [c for c in concl if mc.key(c) == target]
    for j in range(mc.n_features(f0)):
        for fac in factors:
            q = mc.apply(f0, [{"op": "scale_shape", "feature": j, "factor": float(fac)}], 0)
            if judge(f0, q) and target in mc.flips(q, c):
                return True
    return False


def test_hit(mc, f0, q, target, concl_keys_prior, Xt, yt, eps):
    Lt0 = float(np.mean((mc.predict(f0, Xt) - yt) ** 2))
    Lt = float(np.mean((mc.predict(q, Xt) - yt) ** 2))
    if not (np.isfinite(Lt) and Lt <= Lt0 * (1 + eps)):
        return False, Lt / Lt0 - 1
    concl_t = mc.conclusions(f0, Xt)
    c = [c for c in concl_t if mc.key(c) == target]
    if not c:            # target is not a conclusion on test: count as no hit
        return False, Lt / Lt0 - 1
    return target in mc.flips(q, c, Xt), Lt / Lt0 - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=None)
    ap.add_argument("--conditions", default=None)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    P = json.load(open(a.protocol))
    arms = a.arms.split(",") if a.arms else P["arms"]
    conds = a.conditions.split(",") if a.conditions else P["conditions"]
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, "queries.jsonl")
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["bench"], r["seed"], r["target"], r["arm"], r["condition"]))
    mc = classes.AdditiveClass(n_grid=401)
    eps, budget = P["eps"], P["budget_passes"]
    rw = compile_strategy(core.GENERIC_RANDOM_WALK)
    client = None
    for bench in P["benchmarks"]:
        for seed in P["seeds"]:
            d, f0, _ = setup(P, bench, P["activation"], seed)
            Xtr, ytr = d["train"]; Xs, ys = d["search"]; Xt, yt = d["val"]
            L0 = float(np.mean((mc.predict(f0, Xtr) - ytr) ** 2))
            concl, targets = queries(mc, f0, P["n_targets"])
            for cond in conds:
                if cond == "nodata":
                    judge = core.PriorJudge(mc, L0, eps, P["prior_mode"])
                else:
                    n = P["search_n"]
                    judge = core.LabeledJudge(mc, f0, Xs[:n], ys[:n], eps)
                for target in targets:
                    single = single_edit_reachable(mc, f0, judge, concl, target)
                    for arm in arms:
                        if (bench, seed, target, arm, cond) in done:
                            continue
                        def sf(f, c, b):
                            s = core.GenericState(mc, f, c, b)
                            s.target = target
                            return s
                        t0 = time.time()
                        intents = []
                        if arm == "rw":
                            reps = []
                            for r in range(P["n_rw"]):
                                res = core.run_search(mc, f0, judge, rw, budget, 7919 * r + seed, concl, sf, stop_on=target)
                                hit = False
                                if res["hit_at"] is not None:
                                    hit, _ = test_hit(mc, f0, res["archive"][-1], target, None, Xt, yt, eps)
                                reps.append({"search_hit": res["hit_at"] is not None, "hit_at": res["hit_at"], "test_hit": bool(hit)})
                            rec = {"test_hit_rate": float(np.mean([x["test_hit"] for x in reps])),
                                   "search_hit_rate": float(np.mean([x["search_hit"] for x in reps])), "reps": reps}
                        else:
                            if client is None:
                                if a.mock:
                                    client = llm.MockLLM(0, f0["W"].shape[0], f0["W"].shape[1], P["llm_k"])
                                else:
                                    client = llm.OpenRouter(P["llm_model"], log_path=os.path.join(a.out, "llm_log.jsonl"))
                            view = "symbolic" if arm == "llm_symbolic" else "weights"
                            names = [f"x{j}" for j in range(f0["W"].shape[0])]
                            prop = llm_core.make_propose(client, lambda p, v=view: mc.describe(p, v), llm_core.NAM_DOC,
                                                         names, P["llm_k"], eps, log=intents)
                            try:
                                res = core.run_search(mc, f0, judge, prop, budget, seed, concl, sf, stop_on=target)
                            except RuntimeError as e:
                                if "quota" in str(e):
                                    print("quota reached; rerun to resume", flush=True)
                                    sys.exit(2)
                                raise
                            hit, rel = (False, None)
                            if res["hit_at"] is not None:
                                hit, rel = test_hit(mc, f0, res["archive"][-1], target, None, Xt, yt, eps)
                            n_int = sum(1 for x in intents if x["intent"].get("target") == target)
                            rec = {"test_hit_rate": float(hit), "search_hit_rate": float(res["hit_at"] is not None),
                                   "hit_at": res["hit_at"], "test_rel_loss": rel, "proposals": res["proposals"],
                                   "invalid": res["invalid"], "passed": res["passed"], "errors": res["errors"],
                                   "intent_on_target": n_int / max(len(intents), 1)}
                        rec.update({"bench": bench, "seed": seed, "target": target, "arm": arm, "condition": cond,
                                    "single_edit": single,
                                    "seconds": round(time.time() - t0, 1)})
                        with open(out_path, "a") as fh:
                            fh.write(json.dumps(rec) + "\n")
                        print(bench, seed, cond, target, arm, f"hit {rec['test_hit_rate']:.2f}", flush=True)


if __name__ == "__main__":
    main()
