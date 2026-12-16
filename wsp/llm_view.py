"""R18 understanding test: per-edit LLM proposer under RD5/RD6 with two views of the
model. Arms differ only in how candidate models are shown:
  view="weights":  raw per-unit weights (W, C, V, activation), rounded
  view="symbolic": weights-only symbolic summary of each shape function
Feedback is pass/fail of the epsilon test and flipped conclusions only (no loss values,
no data statistics). Intent is declared per proposal and checked by the evaluator.
"""
import json
import numpy as np
from . import nam, nam_dsl, symbolic, llm

SYSTEM = ("You audit a trained Neural Additive Model by editing its weights and activation functions. "
          "Goal: produce alternative models whose loss stays within +{eps:.0f}% of the reference (the epsilon "
          "test) but that break the reference model's conclusions. No data is shown and no weight is fitted to "
          "data; the only feedback is whether a tried candidate passed the epsilon test and which conclusions it "
          "flipped. Reply with a single JSON object and nothing else.")


def view_model(p, view, names):
    if view == "symbolic":
        return symbolic.text(p, names)
    d, h = p["W"].shape
    lines = []
    for j in range(d):
        units = "; ".join(f"u{u}:W={p['W'][j, u]:.2f},C={p['C'][j, u]:.2f},V={p['V'][j, u]:.3f},{nam.ACTS[p['A'][j, u]]}"
                          for u in range(h))
        lines.append(f"  feature {j} ({names[j]}): {units}")
    lines.append(f"  bias b={p['b']:.3f}")
    return "\n".join(lines)


def build_prompt(ctx, archive, view, names, k, max_feedback=12):
    broken = {}
    for _, rec in ctx.live:
        for key in rec["effect"]["flips"]:
            broken[key] = True
    concl = "\n".join(f"- {nam.key(c)}: {'BROKEN' if nam.key(c) in broken else 'unbroken'}" for c in ctx.concl)
    # parents shown: reference + up to 2 accepted candidates that broke the most conclusions
    idx = [0]
    scored = sorted(((len(rec["effect"]["flips"]), i + 1) for i, (_, rec) in enumerate(ctx.live)), reverse=True)
    idx += [i for _, i in scored[:2]]
    models = "\n".join(f"parent {i}{' (reference)' if i == 0 else ''}:\n{view_model(archive[i], view, names)}" for i in idx)
    ops = "\n".join(f"- {op}: " + ", ".join(
        f"{a}=" + (f"int 0..{ctx.d - 1}" if s[0] == "feature" else f"int 0..{ctx.h - 1}" if s[0] == "unit"
                   else f"one of {list(s[1])}" if s[0] == "choice" else f"float in [{s[1]}, {s[2]}]")
        for a, s in spec.items()) for op, spec in nam_dsl.OPS.items())
    fb = [json.dumps({"parent": rec["parent"], "program": rec["program"], "intent": rec.get("intent"),
                      "passed": True, "flipped": rec["effect"]["flips"]}) for _, rec in ctx.live[-max_feedback:]]
    fb += [json.dumps({"program": r["program"], "intent": r.get("intent"), "passed": False,
                       "reason": "invalid program" if str(r.get("reason", "")).startswith("invalid") else "failed epsilon test"})
           for r in ctx.live_rejects[-max_feedback:]]
    user = f"""Model: y = sum_j g_j(x_j) + b; each feature j has {ctx.h} hidden units: g_j(x) = sum_u V[j,u]*act_u(W[j,u]*x + C[j,u]). Inputs are standardized.
Features: {', '.join(f'[{j}] {n}' for j, n in enumerate(names))}

Candidate parents you may edit:
{models}

Conclusions of the reference model (break the unbroken ones):
{concl}
Key format: top1:j = feature j has the largest importance (variance of g_j); order:a>b = importance(a) >= importance(b); sign:j+ / sign:j- = monotone direction of g_j.

Command language (program = list of 1..{nam_dsl.MAX_LEN} commands, each a JSON object with key "op", e.g. {{"op": "scale_shape", "feature": 2, "factor": 0.9}}):
{ops}

Recent outcomes:
{chr(10).join(fb) if fb else '(none yet)'}

Propose exactly {k} edits. Return JSON:
{{"proposals": [{{"parent": <int, one of {idx}>, "intent": {{"target": "<conclusion key>", "reduce": [<features whose importance should fall>], "increase": [<features whose importance should rise>], "rationale": "<one sentence>"}}, "program": [<commands>]}}]}}"""
    return SYSTEM.format(eps=100 * ctx.cfg["eps_search"]), user


def make_proposer(ctx, client, view, names, k):
    state = {"empty": 0}

    def propose(archive, shares):
        system, user = build_prompt(ctx, archive, view, names, k)
        items = llm.parse(client(system, user), len(archive))
        if not items:
            state["empty"] += 1
            if state["empty"] >= 5:
                raise RuntimeError("no usable proposals 5 times in a row")
        else:
            state["empty"] = 0
        return items
    return propose
