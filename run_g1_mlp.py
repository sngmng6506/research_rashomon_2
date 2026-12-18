"""R27 G1 calibration on DEV seeds only (no test split, no LLM). Reports, per target, the planner_numeric and
random-walk results, so benchmark difficulty can be set before the protocol is locked.
  python run_g1_mlp.py --benches nonlinear,triple,interact,control --seeds 99,100,101 --out results/r27_g1
"""
import argparse, csv, json, os, time
import numpy as np
from wsp import core, mlp_bench as MB, ua_planner as UP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benches", default="nonlinear,triple,interact,control")
    ap.add_argument("--seeds", default="99,100,101")
    ap.add_argument("--out", default="results/r27_g1")
    ap.add_argument("--cap", type=float, default=0.3)
    ap.add_argument("--budget", type=int, default=36)
    ap.add_argument("--rw_reps", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--f0_steps", type=int, default=6000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for bench in a.benches.split(","):
        for seed in map(int, a.seeds.split(",")):
            assert seed in (99, 100, 101), "G1 uses dev seeds 99-101 only"
            t0 = time.time()
            d, f0, mc, P = MB.setup(bench, seed, {"hidden": a.hidden, "f0_steps": a.f0_steps})
            Xv, yv = d["search"]
            A = MB.audit_for(mc, f0, P)
            concl = A.make(mc, f0, Xv)
            L0 = float(np.mean((mc.predict(f0, Xv) - yv) ** 2))
            Ltr = float(np.mean((mc.predict(f0, d["train"][0]) - d["train"][1]) ** 2))
            print(f"{bench} {seed}: train mse {Ltr:.3f} search mse {L0:.3f}, {len(concl)} conclusions", flush=True)
            for c in MB.select_targets(concl):
                judge = core.LabeledJudge(mc, f0, Xv, yv, a.cap)
                pl = UP.planner_numeric(mc, f0, judge, A, c, Xv, a.budget)
                rw = [UP.random_walk(mc, f0, core.LabeledJudge(mc, f0, Xv, yv, a.cap), A, c, Xv, a.budget, r)["valid_eps"]
                      for r in range(a.rw_reps)]
                rows.append({"id": MB.target_id(bench, seed, c["key"]), "bench": bench, "seed": seed, "family": c["family"],
                             "type": c["type"], "margin": round(c["margin"], 4), "planner_eps": pl["valid_eps"],
                             "planner_cmd": json.dumps(pl["best"]["cmd"]) if pl["best"] else "",
                             "rw36_found": sum(e is not None for e in rw), "rw36_best": min((e for e in rw if e is not None), default=None)})
                print("  ", rows[-1]["id"], "planner", pl["valid_eps"], "rw", rows[-1]["rw36_found"], "/", a.rw_reps, flush=True)
            print(f"  ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(a.out, "g1_targets.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    solved = [r for r in rows if r["planner_eps"] is not None]
    print(f"planner solves {len(solved)}/{len(rows)} = {len(solved) / len(rows):.0%} (G1 target 30-70%)")
    for fam in sorted({r["family"] for r in rows}):
        rs = [r for r in rows if r["family"] == fam]
        print(f"  {fam}: planner {sum(r['planner_eps'] is not None for r in rs)}/{len(rs)}, rw36 any {sum(r['rw36_found'] > 0 for r in rs)}/{len(rs)}")


if __name__ == "__main__":
    main()
