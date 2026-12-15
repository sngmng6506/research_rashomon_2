"""NAM Rashomon-set construction and conclusion robustness (eps*) experiment.

python run_nam.py --protocol protocol/nam1.json --out results/nam1 [--jobs 2]
python run_nam.py --protocol protocol/nam1.json --tune-grad --out results/nam1_dev   (dev seed only)
"""
import argparse, csv, hashlib, json, os, time, itertools
from multiprocessing import Pool
import numpy as np
from wsp import data, nam, nam_methods, nam_oracle, nam_dsl

BENCH = ["linear", "nonlinear", "control", "triple"]
ACTS = ["tanh", "relu"]


def setup(proto, bench, act, seed):
    rng = np.random.default_rng(1000 * seed + 10 * BENCH.index(bench) + ACTS.index(act) + 7)
    d = data.make(bench, seed, proto["n_per_split"])
    f0 = nam.init(rng, data.D, proto["hidden_per_feature"], act)
    nam.train(f0, *d["train"], act, proto["f0_steps"], lr=proto["f0_lr"])
    if proto.get("set_split", "search") == "train":
        # NAM2: the set and conclusions live on f0's own training data; finish f0 with
        # an exact output-layer refit there so the head class cannot beat it.
        d["search"] = d["train"]
        from wsp import nam_dsl
        nam_dsl.repair(f0, *d["train"], act, [], 0, 0.0)
    return d, f0, rng


def evaluate(proto, d, f0, act, entries):
    """Per-conclusion min eps (floored at 0) among val-valid archive members that flip it."""
    Xs, ys = d["search"]
    Xv, yv = d["val"]
    L0, Lv0 = nam.mse(f0, Xs, ys, act), nam.mse(f0, Xv, yv, act)
    concl = nam.conclusions(f0, Xs, act, proto["sign_min_share"], proto.get("order_min_share", 0.0))
    best = {nam.key(c): float("inf") for c in concl}
    faithful = {nam.key(c): float("inf") for c in concl}
    tau = proto.get("faithful_repair_share", 1.0)
    n_val_invalid = 0
    for p, rec in entries:
        if nam.mse(p, Xv, yv, act) > Lv0 * (1 + proto["eps_val"]):
            n_val_invalid += 1
            continue
        e = max(0.0, nam.mse(p, Xs, ys, act) / L0 - 1)
        I, s = nam.importance(p, Xs, act), nam.direction(p, Xs, act)
        for c in concl:
            if not nam.holds(c, I, s):
                k = nam.key(c)
                best[k] = min(best[k], e)
                if rec and "effect" in rec and rec["effect"]["repair_share"] <= tau:
                    faithful[k] = min(faithful[k], e)
    return concl, best, n_val_invalid, faithful


def run_job(args):
    proto, bench, act, seed, methods_cfg = args
    d, f0, rng = setup(proto, bench, act, seed)
    Xs, ys = d["search"]
    hc = nam_oracle.HeadClass(f0, Xs, ys, act)
    concl = nam.conclusions(f0, Xs, act, proto["sign_min_share"], proto.get("order_min_share", 0.0))
    # repair-only baseline: refit without any edit; conclusions it flips are excluded
    ro = nam.copy(f0)
    nam_dsl.repair(ro, Xs, ys, act, [], proto.get("repair_steps", 0), proto["repair_lr"])
    Iro, sro = nam.importance(ro, Xs, act), nam.direction(ro, Xs, act)
    repair_only = {nam.key(c) for c in concl if not nam.holds(c, Iro, sro)}
    head = {}
    for c in concl:
        e = hc.eps_star(c, proto["eps_search"])
        head[nam.key(c)] = max(0.0, e) if np.isfinite(e) else e
    rows, conc_rows, records = [], [], []
    for mname, mspec in methods_cfg.items():
        cfg = dict(proto); cfg.update(mspec.get("cfg", {}))
        ctx = nam_methods.Ctx(d, act, f0, cfg, np.random.default_rng(rng.integers(2 ** 32)))
        ctx.tag = f"{bench}_{act}_s{seed}_{mname}"
        t0 = time.time()
        entries, stats = nam_methods.METHODS[mspec["fn"]](ctx, proto["budget_passes"])
        wall = time.time() - t0
        _, best, n_vi, faithful = evaluate(proto, d, f0, act, entries)
        # verification layer for DSL methods: minimize the lowest-eps flipping record per conclusion
        rshare, minlen, min_cost = [], [], 0
        if mspec["fn"].endswith("dsl"):
            im = [rec.get("intent_match") for _, rec in entries if rec.get("intent_match") is not None]
            by_c = {}
            for p, rec in entries:
                for k in rec["effect"]["flips"]:
                    if k not in by_c or rec["effect"]["eps"] < by_c[k][1]["effect"]["eps"]:
                        by_c[k] = (p, rec)
            archive_parents = None
            for k, (p, rec) in list(by_c.items())[:proto["minimize_max"]]:
                rshare.append(rec["effect"]["repair_share"])
                parent = _parent_params(entries, f0, rec)
                target = next(c for c in concl if nam.key(c) == k)
                mp, used = nam_dsl.minimize(rec["program"], rec["seed"], parent, target, concl, ctx)
                min_cost += used
                minlen.append(len(mp))
                records.append({"intent": rec.get("intent"), "intent_match": rec.get("intent_match"), "bench": bench, "act": act, "seed": seed, "method": mname, "conclusion": k,
                                "program": rec["program"], "minimal_program": mp, "effect": rec["effect"],
                                "summary": nam_dsl.summary(mp if mp else rec["program"], rec["effect"], d["features"])})
        hf = [k for k, v in head.items() if np.isfinite(v)]
        found = [k for k, v in best.items() if np.isfinite(v)]
        found_ex = [k for k in found if k not in repair_only]
        row = {"bench": bench, "act": act, "seed": seed, "method": mname,
               "n_concl": len(concl), "head_flippable": len(hf), "found": len(found),
               "repair_only_flips": len(repair_only), "found_excl_repair_only": len(found_ex),
               "found_faithful": sum(np.isfinite(faithful[k]) and k not in repair_only for k in faithful),
               "found_head_flippable": sum(np.isfinite(best[k]) for k in hf),
               "beyond_head": sum(np.isfinite(best[k]) and not np.isfinite(head[k]) for k in best),
               "le_head": sum(np.isfinite(best[k]) and best[k] <= head[k] + 1e-3 for k in hf),
               "median_eps_found": float(np.median([best[k] for k in found])) if found else float("nan"),
               "archive": len(entries), "val_invalid": n_vi, "wall_s": round(wall, 1),
               "median_repair_share": float(np.median(rshare)) if rshare else float("nan"),
               "mean_min_prog_len": float(np.mean(minlen)) if minlen else float("nan"),
               "minimize_passes": min_cost,
               "intent_match_rate": float(np.mean(im)) if mspec["fn"].endswith("dsl") and im else float("nan"),
               "faithful_record_share": float(np.mean([rec["effect"]["repair_share"] <= proto.get("faithful_repair_share", 1.0)
                                                      for _, rec in entries if rec.get("effect") and rec["effect"]["flips"]]))
                                        if mspec["fn"].endswith("dsl") and any(rec.get("effect") and rec["effect"]["flips"] for _, rec in entries) else float("nan")}
        row.update({k: v for k, v in stats.items()})
        rows.append(row)
        for c in concl:
            k = nam.key(c)
            conc_rows.append({"bench": bench, "act": act, "seed": seed, "method": mname, "conclusion": k,
                              "eps_head": head[k], "eps_found": best[k], "eps_faithful": faithful[k],
                              "repair_only_flip": k in repair_only})
    return rows, conc_rows, records


def _parent_params(entries, f0, rec):
    """Archive index 0 is f0; index i>0 is entries[i-1] (DSL archive order)."""
    i = rec["parent"]
    return f0 if i == 0 else entries[i - 1][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--tune-grad", action="store_true")
    a = ap.parse_args()
    raw = open(a.protocol, "rb").read()
    proto = json.loads(raw)
    os.makedirs(a.out, exist_ok=True)
    if a.tune_grad:
        grid = proto["grad_tuning"]
        methods = {f"tg_mu{mu}_lr{lr}": {"fn": "targeted_grad", "cfg": {"al_mu": mu, "grad_lr": lr}}
                   for mu, lr in itertools.product(grid["al_mu"], grid["grad_lr"])}
        seeds = grid["dev_seeds"]
    else:
        methods = proto["methods"]
        seeds = proto["seeds"]
        if "llm" in proto:
            proto["llm"]["log_dir"] = os.path.join(a.out, "llm_logs")
            for ms in methods.values():   # method-level llm overrides must keep logging
                if "llm" in ms.get("cfg", {}):
                    ms["cfg"]["llm"].setdefault("log_dir", proto["llm"]["log_dir"])
    jobs = [(proto, b, act, s, methods) for b in proto["benchmarks"] for act in proto["activations"] for s in seeds]
    t0 = time.time()
    with Pool(a.jobs) as pool:
        out = pool.map(run_job, jobs)
    for name, idx in [("runs.csv", 0), ("conclusions.csv", 1)]:
        rows = [r for o in out for r in o[idx]]
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(a.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, "records.json"), "w") as f:
        json.dump([r for o in out for r in o[2]], f)
    code = b"".join(open(os.path.join("wsp", f), "rb").read() for f in sorted(os.listdir("wsp")) if f.endswith(".py"))
    man = {"protocol_sha256": hashlib.sha256(raw).hexdigest(),
           "code_sha256": hashlib.sha256(code + open(__file__, "rb").read()).hexdigest(),
           "jobs": len(jobs), "wall_s": round(time.time() - t0, 1), "tune_grad": a.tune_grad}
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(json.dumps(man))


if __name__ == "__main__":
    main()
