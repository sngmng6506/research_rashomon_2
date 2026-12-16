"""R16 selection and test (CPU only, no LLM).

python run_r16_test.py --protocol protocol/r16_test.json --evo results/r16_evo --out results/r16_test
"""
import argparse, hashlib, json, os, time
import numpy as np
from run_nam import setup
from wsp import strategy


def instances(proto, spec):
    out = []
    for b in spec["benchmarks"]:
        for act in spec["activations"]:
            for s in spec["seeds"]:
                d, f0, _ = setup(proto, b, act, s)
                out.append((b, (f0, d, act, s)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True); ap.add_argument("--evo"); ap.add_argument("--out", required=True)
    ap.add_argument("--strategy", help="frozen strategy file: skip selection")
    a = ap.parse_args()
    raw = open(a.protocol, "rb").read(); proto = json.loads(raw)
    os.makedirs(a.out, exist_ok=True)
    if a.strategy:
        src = open(a.strategy).read()
        chosen = {"id": "frozen:" + a.strategy}
        test_and_save(proto, raw, src, chosen, a.out)
        return
    # 1) selection: top-k distinct programs by evolution score, re-scored on selection seeds (search split)
    progs = [json.loads(l) for l in open(os.path.join(a.evo, "programs.jsonl"))]
    progs = [p for p in progs if p.get("status") == "ok"]
    seen, cands = set(), []
    for p in sorted(progs, key=lambda p: -p["score"]):
        if p["id"] not in seen:
            seen.add(p["id"]); cands.append(p)
        if len(cands) >= proto["selection_top_k"]:
            break
    sel_inst = [x for _, x in instances(proto, proto["selection"])]
    sel = []
    seed_src = getattr(strategy, proto.get("seed_strategy", "SEED_STRATEGY"))
    for p in cands + [{"id": "seed", "src": seed_src, "score": None}]:
        sc, det = strategy.evaluate(p["src"], sel_inst, proto, 600, 580)
        sel.append({"id": p["id"], "evo_score": p["score"], "selection_score": sc, "status": det.get("status")})
        print("selection", p["id"], p["score"], round(sc, 4), flush=True)
    chosen = max([s for s in sel if s["id"] != "seed"], key=lambda s: s["selection_score"])
    src = next(p["src"] for p in cands if p["id"] == chosen["id"])
    open(os.path.join(a.out, "chosen_strategy.py"), "w").write(src)
    json.dump(sel, open(os.path.join(a.out, "selection.json"), "w"), indent=1)
    test_and_save(proto, raw, src, chosen, a.out)


def test_and_save(proto, raw, src, chosen, out):
    # 2) test: frozen strategies, test-split scoring
    only = proto.get("only_methods")
    methods = {"evolved": src, "seed_random": strategy.SEED_STRATEGY, "qd": strategy.QD_STRATEGY,
               "hand": strategy.HAND_HEURISTIC, "random_walk": strategy.RANDOM_WALK}
    for name, path in proto.get("extra_strategies", {}).items():
        methods[name] = open(path).read()
    if only:
        methods = {k: v for k, v in methods.items() if k in only}
    rows = []
    for split_name, spec in proto["test"].items():
        inst = instances(proto, spec)
        for m, s in methods.items():
            recs = strategy.evaluate_final(s, [x for _, x in inst], proto)
            for (b, x), r in zip(inst, recs):
                f = r["final"]
                rows.append({"split": split_name, "bench": b, "act": x[2], "seed": x[3], "method": m,
                             "test_score": f["test_score"], "test_found": f["test_found"], "test_concl": f["test_concl"],
                             "search_passed": f["search_passed"], "test_valid_members": f["test_valid_members"],
                             "proposals": r["proposals"], "invalid": r["invalid"], "errors": r["errors"]})
            print("test", split_name, m, round(np.mean([r["test_score"] for r in rows if r["method"] == m and r["split"] == split_name]), 4), flush=True)
    json.dump(rows, open(os.path.join(out, "test_rows.json"), "w"))
    json.dump({"protocol_sha256": hashlib.sha256(raw).hexdigest(), "chosen": chosen,
               "chosen_sha1": hashlib.sha1(src.encode()).hexdigest()}, open(os.path.join(out, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
