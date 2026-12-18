"""R27: LLM validity on MLPs. Commands:
  targets                      list targets (needs f0 training, no test data)
  baselines                    planner_numeric, proxy_es, rw36 (no tokens)
  llm --arm llm_pd --rep 0     LLM arm driven by sub-agents through files; prints PENDING <prompt files>; rerun after
                               the responses are written next to them (<base>.response.txt). Resumable.
  summary                      per-target table and the pre-registered test
All commands write under --out and skip completed (id, arm, rep).
"""
import argparse, json, os, pickle, sys
import numpy as np
from wsp import core, llm_core, mlp_bench as MB, ua_planner as UP, pd_hints as H, mlp_class as MC


class Pending(BaseException):
    pass


class FileLLM:
    def __init__(self, io_dir, qid, max_calls):
        self.io, self.qid, self.n, self.calls, self.max_calls = io_dir, qid, 0, 0, max_calls

    def __call__(self, system, user):
        self.n += 1
        if self.n > self.max_calls:
            return "{}"
        base = os.path.join(self.io, f"{self.qid}_r{self.n}")
        if os.path.exists(base + ".response.txt"):
            self.calls += 1
            return open(base + ".response.txt", encoding="utf-8").read()
        with open(base + ".prompt.txt", "w", encoding="utf-8") as fh:
            fh.write("=== SYSTEM ===\n" + system + "\n\n=== USER ===\n" + user + "\n")
        raise Pending(base)


def load_models(P, cache):
    os.makedirs(cache, exist_ok=True)
    for bench, seed in P["models"]:
        path = os.path.join(cache, f"{bench}_{seed}.pkl")
        if not os.path.exists(path):
            d, f0, mc, _ = MB.setup(bench, seed, P)
            pickle.dump((d, f0), open(path, "wb"))
        d, f0 = pickle.load(open(path, "rb"))
        yield bench, seed, d, f0, MC.MLPClass(P["activation"])


def test_check(mc, A, f0, q, key, Xt, yt):
    Lt0 = float(np.mean((mc.predict(f0, Xt) - yt) ** 2))
    te = float(np.mean((mc.predict(q, Xt) - yt) ** 2)) / Lt0 - 1
    ct = [c for c in A.make(mc, f0, Xt) if c["key"] == key]
    return te, bool(ct) and key in A.flips(mc, q, ct, Xt)


def done_set(path):
    return {(r["id"], r["arm"], r["rep"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()


def append(path, rec):
    with open(path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--protocol", default="protocol/r27_mlp.json")
    ap.add_argument("--out", default="results/r27")
    ap.add_argument("--arm", default="llm_pd")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--io", default=os.path.join(os.environ.get("TEMP", "/tmp"), "r27_io"))
    ap.add_argument("--only", default=None, help="comma list of target ids")
    ap.add_argument("--rw_reps", type=int, default=20)
    ap.add_argument("--es_reps", type=int, default=3)
    ap.add_argument("--shard", default=None, help="i/n: process every n-th target (baselines only)")
    a = ap.parse_args()
    P = json.load(open(a.protocol))
    os.makedirs(a.out, exist_ok=True)
    T = []
    for bench, seed, d, f0, mc in load_models(P, os.path.join(a.out, "f0")):
        Xv, yv = d["search"]
        A = MB.audit_for(mc, f0, P)
        concl = A.make(mc, f0, Xv)
        for c in MB.select_targets(concl, [(f, tuple(t), k) for f, t, k in P["target_rule"]]):
            T.append((bench, seed, d, f0, mc, A, c))
    if a.only:
        keep = set(a.only.split(","))
        T = [t for t in T if MB.target_id(t[0], t[1], t[6]["key"]) in keep]
    cap, budget = P["cap"], P["budget_passes"]

    if a.cmd == "targets":
        rows = [{"id": MB.target_id(b, s, c["key"]), "family": c["family"], "type": c["type"], "margin": c["margin"]} for b, s, _, _, _, _, c in T]
        json.dump(rows, open(os.path.join(a.out, "targets.json"), "w"), indent=1)
        print(len(rows), "targets")
        for r in rows:
            print(r)
        return

    if a.cmd == "baselines":
        sh = None
        if a.shard:
            si, sn = map(int, a.shard.split("/"))
            T = T[si::sn]
            sh = si
        path = os.path.join(a.out, "baselines.jsonl" if sh is None else f"baselines_s{sh}.jsonl")
        done = done_set(path)
        for b, s, d, f0, mc, A, c in T:
            Xv, yv = d["search"]
            i = MB.target_id(b, s, c["key"])
            jobs = [("planner_numeric", 0)] + [("proxy_es", r) for r in range(a.es_reps)] + [("rw36", r) for r in range(a.rw_reps)]
            for arm, rep in jobs:
                if (i, arm, rep) in done:
                    continue
                judge = core.LabeledJudge(mc, f0, Xv, yv, cap)
                if arm == "planner_numeric":
                    r = UP.planner_numeric(mc, f0, judge, A, c, Xv, budget)
                elif arm == "proxy_es":
                    r = UP.proxy_es(mc, f0, judge, A, c, Xv, budget, seed=s + 1000 * rep)
                else:
                    r = UP.random_walk(mc, f0, judge, A, c, Xv, budget, s + 1000 * rep)
                rec = {"id": i, "arm": arm, "rep": rep, "valid_eps": r["valid_eps"]}
                best = r.get("best")
                if best and arm != "rw36":
                    q = mc.apply(f0, [best["cmd"]] if isinstance(best["cmd"], dict) else best["cmd"], 0)
                    rec["test_eps"], rec["test_flip"] = test_check(mc, A, f0, q, c["key"], d["val"][0], d["val"][1])
                append(path, rec)
            print("baselines done", i, flush=True)
        return

    if a.cmd == "llm":
        path = os.path.join(a.out, "llm.jsonl")
        done = done_set(path)
        os.makedirs(a.io, exist_ok=True)
        pending = []
        for b, s, d, f0, mc, A, c in T:
            Xv, yv = d["search"]
            Xt, yt = d["val"]
            i = MB.target_id(b, s, c["key"])
            if (i, a.arm, a.rep) in done:
                continue
            names = [f"x{j}" for j in range(mc.n_features(f0))]
            client = FileLLM(a.io, f"{a.arm}_r{a.rep}_{i}", P["llm_calls"])
            extra = H.target_pd(mc, A, c, Xv) if a.arm == "llm_pd" else None
            prop = llm_core.make_propose(client, lambda p: mc.describe(p, "symbolic", names), MC.mlp_doc(P["activation"]),
                                         names, P["llm_k"], cap, objective="min", extra=extra, example=MC.UA_EXAMPLE)
            judge = core.LabeledJudge(mc, f0, Xv, yv, cap)
            hist = []

            def sf(f, cc, bb, target=c["key"]):
                st = core.GenericState(mc, f, cc, bb, A)
                st.target = target
                hist.append(st)
                return st
            try:
                res = core.run_search(mc, f0, judge, prop, budget, s + 1000 * a.rep, A.make(mc, f0, Xv), sf, audit=A, audit_X=Xv)
            except Pending as e:
                pending.append(str(e) + ".prompt.txt")
                continue
            best = None
            for h in hist[0].history:
                if h.get("passed") and c["key"] in h["flipped"] and (best is None or h["loss_change"] < best[0]):
                    best = (h["loss_change"], h["archive_index"])
            rec = {"id": i, "arm": a.arm, "rep": a.rep, "valid_eps": None, "proposals": res["proposals"],
                   "invalid": res["invalid"], "passed": res["passed"], "calls": client.calls}
            if best:
                rec["valid_eps"] = best[0]
                rec["test_eps"], rec["test_flip"] = test_check(mc, A, f0, res["archive"][best[1]], c["key"], Xt, yt)
            append(path, rec)
            print("DONE", i, rec["valid_eps"], flush=True)
        for p in pending:
            print("PENDING", p)
        return


if __name__ == "__main__":
    main()
