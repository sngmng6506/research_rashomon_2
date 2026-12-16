"""R18 step 1: does a symbolic view improve the LLM's understanding of weight edits?

python run_understanding.py --protocol protocol/r18_understanding.json --out results/r18_understanding [--mock]
"""
import argparse, hashlib, json, os, time
import numpy as np
from run_nam import setup
from wsp import nam, nam_methods, llm, llm_view, strategy


def test_found(archive, f0, d, act, cfg):
    res = {"archive": [f0] + archive, "passed": len(archive)}
    return strategy.final_metrics(res, f0, d, act, cfg)


def run_arm(proto, b, act, s, view, client):
    d, f0, rng = setup(proto, b, act, s)
    cfg = dict(proto)
    ctx = nam_methods.Ctx(d, act, f0, cfg, np.random.default_rng(1000 + s))
    ctx.tag = f"{b}_{act}_s{s}_{view}"
    propose = llm_view.make_proposer(ctx, client, view, d["features"], proto["k"])
    aborted = None
    try:
        out, stats = nam_methods.dsl_search(ctx, proto["budget_passes"], propose)
    except RuntimeError as e:
        out, stats, aborted = list(ctx.live), {"proposals": None}, str(e)
    recs = [r for _, r in out]
    n_prop = stats.get("proposals") or (len(recs) + len(ctx.live_rejects))
    tgt = sum(1 for r in recs if r.get("intent", {}).get("target") in r["effect"]["flips"])
    im = sum(1 for r in recs if r.get("intent_match"))
    fin = test_found([p for p, _ in out], f0, d, act, cfg)
    return {"bench": b, "act": act, "seed": s, "view": view, "proposals": n_prop, "passed": len(recs),
            "pass_rate": len(recs) / max(n_prop, 1), "target_flip_rate": tgt / max(n_prop, 1),
            "intent_match_rate": im / max(n_prop, 1), "test_found": fin["test_found"], "test_concl": fin["test_concl"],
            "test_score": fin["test_score"], "invalid": stats.get("invalid_program"), "aborted": aborted}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    raw = open(a.protocol, "rb").read(); proto = json.loads(raw)
    os.makedirs(a.out, exist_ok=True)
    rows_path = os.path.join(a.out, "rows.json")
    # resume: keep completed arms, drop aborted ones (e.g. quota) so they are rerun
    rows = [r for r in json.load(open(rows_path)) if not r.get("aborted")] if os.path.exists(rows_path) else []
    done = {(r["act"], r["seed"], r["view"]) for r in rows}
    for s in proto["seeds"]:
        for act in proto["activations"]:
            for view in proto["views"]:
                if (act, s, view) in done:
                    continue
                if a.mock:
                    client = llm.MockLLM(seed=s, d=6, h=proto["hidden_per_feature"], k=proto["k"])
                else:
                    L = proto["llm"]
                    client = llm.OpenRouter(L["model"], L["max_tokens"], L["temperature"], None,
                                            os.path.join(a.out, f"llm_{act}_s{s}_{view}.jsonl"), timeout=L.get("timeout", 300))
                r = run_arm(proto, proto["benchmark"], act, s, view, client)
                r["llm_calls"] = client.calls
                rows.append(r)
                print(json.dumps(r), flush=True)
                json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"), indent=1)
                if r["aborted"] and "quota" in r["aborted"]:
                    print("quota reached: stopping", flush=True)
                    return
            # random-walk reference at the same budget (no LLM)
            if (act, s, "random_walk") in done:
                continue
            d, f0, _ = setup(proto, proto["benchmark"], act, s)
            src = strategy.RANDOM_WALK
            res = strategy.run_instance(strategy.compile_strategy(src), f0, d, act, proto, s)
            fin = strategy.final_metrics(res, f0, d, act, proto)
            rows.append({"bench": proto["benchmark"], "act": act, "seed": s, "view": "random_walk",
                         "proposals": res["proposals"], "passed": res["passed"],
                         "pass_rate": res["passed"] / max(res["proposals"], 1), "test_found": fin["test_found"],
                         "test_concl": fin["test_concl"], "test_score": fin["test_score"]})
            json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"), indent=1)
    json.dump({"protocol_sha256": hashlib.sha256(raw).hexdigest()}, open(os.path.join(a.out, "manifest.json"), "w"))


if __name__ == "__main__":
    main()
