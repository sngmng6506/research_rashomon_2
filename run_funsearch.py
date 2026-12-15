"""R16 FunSearch evolution.

python run_funsearch.py --protocol protocol/r16_evo.json --out results/r16_evo [--mock]
Env for real runs: LLM_BASE_URL, LLM_API_KEY (never logged).
"""
import argparse, hashlib, json, os, time
from run_nam import setup
from wsp import funsearch, llm


def build_instances(proto, split):
    inst = []
    for b in proto[split]["benchmarks"]:
        for act in proto[split]["activations"]:
            for s in proto[split]["seeds"]:
                d, f0, _ = setup(proto, b, act, s)
                inst.append((f0, d, act, s))
    return inst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    raw = open(a.protocol, "rb").read()
    proto = json.loads(raw)
    os.makedirs(a.out, exist_ok=True)
    inst = build_instances(proto, "evolution")
    if a.mock:
        client = funsearch.MockEvoLLM(0)
    else:
        L = proto["llm"]
        client = llm.OpenRouter(L["model"], L["max_tokens"], L["temperature"], None,
                                os.path.join(a.out, "llm_calls.jsonl"), timeout=L.get("timeout", 300))
    logf = open(os.path.join(a.out, "evolution.log"), "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
    t0 = time.time()
    db = funsearch.run(proto, inst, client, a.out, log)
    json.dump({"protocol_sha256": hashlib.sha256(raw).hexdigest(), "wall_s": round(time.time() - t0, 1),
               "best_score": db.best()["score"], "best_id": db.best()["id"],
               "llm_calls": client.calls, "llm_failures": client.failures},
              open(os.path.join(a.out, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
