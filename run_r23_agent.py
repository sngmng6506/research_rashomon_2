"""R23 (exploratory): the proposer is a fresh, context-free Claude sub-agent per round,
driven by hand through files (no API cost).

Each invocation replays the stored responses of a query from the start (the run is
deterministic given the seed) and either finishes the query or stops at the next call,
writing the prompt to <out>/io/<qid>_r<n>.prompt.txt and printing PENDING. The driver
gives that file to a new sub-agent, which writes <qid>_r<n>.response.txt; then rerun.

Queries: R21 conclusions that a data-using oracle broke on test but the label-free random
walk missed in 5 of 5 runs. Same judge, view and verification as R22 (symbolic view,
real feature names, prior stationary judge). k proposals per call, max_calls per query.

  python3 run_r23_agent.py --r21 <conclusions.jsonl> --protocol protocol/r21_types.json --out results/r23_agent
"""
import argparse, json, os, pickle
import numpy as np
from run_nam import setup
from run_r21 import audit_for, test_flip
from wsp import core, classes, llm_core, data


class Pending(BaseException):      # not caught by the search loop
    pass


class FileLLM:
    def __init__(self, io_dir, qid, max_calls):
        self.io, self.qid, self.n, self.calls, self.max_calls = io_dir, qid, 0, 0, max_calls

    def __call__(self, system, user):
        self.n += 1
        if self.n > self.max_calls:
            return "{}"          # call budget spent: no proposals (the loop then ends)
        base = os.path.join(self.io, f"{self.qid}_r{self.n}")
        if os.path.exists(base + ".response.txt"):
            self.calls += 1
            return open(base + ".response.txt").read()
        with open(base + ".prompt.txt", "w") as fh:
            fh.write("=== SYSTEM ===\n" + system + "\n\n=== USER ===\n" + user + "\n")
        raise Pending(base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r21", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--max_calls", type=int, default=3)
    ap.add_argument("--io", default="/tmp/r23_io")
    a = ap.parse_args()
    P = json.load(open(a.protocol))
    rows = [json.loads(l) for l in open(a.r21)]
    qs = [r for r in rows if r["oracle_test"] and r["on_test"] and r["rw_hit_rate"] == 0]
    io = a.io; os.makedirs(io, exist_ok=True)
    cache_dir = os.path.join(a.out, "f0"); os.makedirs(cache_dir, exist_ok=True)
    mc = classes.AdditiveClass(n_grid=401)
    eps, budget = P["eps"], a.k * 2 * a.max_calls
    results, pending = [], []
    for q in qs:
        qid = f"{q['bench']}_{q['seed']}_{q['key'].replace(':', '').replace('>', 'gt').replace('+', 'p').replace('-', 'm')}"
        cpath = os.path.join(cache_dir, f"{q['bench']}_{q['seed']}.pkl")
        if os.path.exists(cpath):
            d, f0 = pickle.load(open(cpath, "rb"))
        else:
            d, f0, _ = setup(P, q["bench"], P["activation"], q["seed"])
            pickle.dump((d, f0), open(cpath, "wb"))
        A = audit_for(mc, f0, P, f0["W"].shape[0])
        concl, concl_t = A.make(mc, f0), A.make(mc, f0, d["val"][0])
        Xtr, ytr = d["train"]; Xt, yt = d["val"]
        judge = core.PriorJudge(mc, float(np.mean((mc.predict(f0, Xtr) - ytr) ** 2)), eps, "stationary")
        client = FileLLM(io, qid, a.max_calls)
        prop = llm_core.make_propose(client, lambda p: mc.describe(p, "symbolic"), llm_core.NAM_DOC,
                                     list(data.FEATURES[q["bench"]]), a.k, eps)

        def sf(f, c, b, target=q["key"]):
            s = core.GenericState(mc, f, c, b, A)
            s.target = target
            return s
        try:
            res = core.run_search(mc, f0, judge, prop, budget, q["seed"], concl, sf, stop_on=q["key"], audit=A)
        except Pending as e:
            pending.append(str(e) + ".prompt.txt")
            continue
        hit = res["hit_at"] is not None and test_flip(mc, A, f0, res["archive"][-1], q["key"], Xt, yt, eps, concl_t)
        results.append({"qid": qid, "bench": q["bench"], "seed": q["seed"], "key": q["key"], "calls": client.calls,
                        "proposals": res["proposals"], "invalid": res["invalid"], "passed": res["passed"],
                        "search_hit": res["hit_at"] is not None, "hit_at": res["hit_at"], "test_hit": bool(hit)})
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    for r in results:
        print("DONE", r["qid"], "test_hit" if r["test_hit"] else ("search_only" if r["search_hit"] else "miss"), r["calls"], "calls")
    for p in pending:
        print("PENDING", p)


if __name__ == "__main__":
    main()
