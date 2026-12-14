"""R15 step 1: non-LLM comparators on synthetic benchmarks.

python run_step1.py --protocol protocol/step1.json --out results/step1 [--jobs 2] [--limit N]
"""
import argparse, csv, hashlib, json, os, time
from multiprocessing import Pool
import numpy as np
from wsp import data, mlp, methods, metrics, oracle


def run_job(args):
    proto, bench, act, seed = args
    rng = np.random.default_rng(10_000 * seed + 100 * ["linear", "nonlinear", "control"].index(bench)
                                + ["relu", "tanh", "gelu", "silu"].index(act))
    d = data.make(bench, seed, proto["n_per_split"])
    f0 = mlp.init(rng, data.D, proto["hidden_units"], act)
    mlp.train(f0, *d["train"], act, proto["f0_train"]["steps"], lr=proto["f0_train"]["lr"])
    Xv, yv = d["val"]
    val_cap = mlp.mse(f0, Xv, yv, act) * (1 + proto["eps_rel"])
    Xq = d["q_test"][0]
    s = d["s"]
    try:
        cap = mlp.mse(f0, *d["search"], act) * (1 + proto["eps_search_rel"])
        head_D, head_DP = oracle.head_diameter(f0, *d["search"], Xq, act, cap)
        head_D, head_DP = head_D / s, head_DP / s
    except ValueError:
        head_D = head_DP = float("nan")
    rows, programs = [], {}
    for name, (fn, qkind) in methods.METHODS.items():
        ctx = methods.Ctx(d, act, f0, proto, np.random.default_rng(rng.integers(2 ** 32)))
        t0 = time.time()
        arch, meta, stats = fn(ctx, proto["budget_passes"])
        wall = time.time() - t0
        valid = [p for p in arch if mlp.mse(p, Xv, yv, act) <= val_cap]
        models = [f0] + valid
        Vp = np.array([metrics.t_pred(p, Xq, act, s) for p in models])
        Vr = np.array([metrics.t_rel(p, Xv, act) for p in models])
        Dp, Dr = metrics.pdist_rms(Vp), metrics.pdist_l1(Vr)
        row = {"bench": bench, "act": act, "seed": seed, "method": name, "q_use": qkind,
               "found": len(arch), "val_valid": len(valid), "val_invalid": len(arch) - len(valid),
               "D_pred": metrics.diameter(Dp), "D_rel": metrics.diameter(Dr),
               "head_oracle_D": head_D, "head_oracle_DP": head_DP, "wall_s": round(wall, 2)}
        for k, v in stats.items():
            row[k] = v
        for dl in proto["delta_pred"]:
            row[f"N_pred@{dl}"] = metrics.packing(Dp, dl)
        for dl in proto["delta_rel"]:
            row[f"N_rel@{dl}"] = metrics.packing(Dr, dl)
        rows.append(row)
        if meta and "program" in meta[0]:
            programs[name] = [m["program"] for m in meta[:20]]
    return rows, {"bench": bench, "act": act, "seed": seed, "sample_programs": programs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    raw = open(a.protocol, "rb").read()
    proto = json.loads(raw)
    os.makedirs(a.out, exist_ok=True)
    code = b"".join(open(os.path.join("wsp", f), "rb").read() for f in sorted(os.listdir("wsp")) if f.endswith(".py"))
    manifest = {"protocol_sha256": hashlib.sha256(raw).hexdigest(),
                "code_sha256": hashlib.sha256(code + open(__file__, "rb").read()).hexdigest()}
    jobs = [(proto, b, act, sd) for b in proto["benchmarks"] for act in proto["activations"] for sd in proto["seeds"]]
    if a.limit:
        jobs = jobs[:a.limit]
    t0 = time.time()
    with Pool(a.jobs) as pool:
        out = pool.map(run_job, jobs)
    rows = [r for rs, _ in out for r in rs]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(a.out, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "programs.json"), "w") as f:
        json.dump([p for _, p in out], f)
    manifest["wall_s"] = round(time.time() - t0, 1)
    manifest["jobs"] = len(jobs)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
