"""Class-independent LLM proposer for the core loop (RD9/RD10, R20).

Under RD6 the LLM sees only: the model view supplied by the adapter (weights, or the
weights-only symbolic summary), the conclusions to audit (optionally one target), the
edit language, and per-candidate pass/fail + flipped conclusions. No data, no loss values.
"""
import json
from . import llm

SYSTEM = ("You audit a trained model by editing its weights and activation functions. Goal: an alternative "
          "model whose loss stays within +{eps:.0f}% of the reference (the epsilon test) but that breaks {goal}. "
          "No data is shown and nothing is fitted to data; the only feedback is whether a tried candidate passed "
          "the epsilon test and which conclusions it flipped. Small, coordinated edits pass more often than large "
          "ones. Reply with a single JSON object and nothing else.")


def _ops_text(spec):
    def arg(s):
        if s[0] in ("feature", "unit"):
            return f"int {s[1]}..{s[2]}"
        if s[0] == "choice":
            return f"one of {list(s[1])}"
        return f"float in [{s[1]}, {s[2]}]"
    return "\n".join(f"- {op}: " + ", ".join(f"{a}={arg(s)}" for a, s in args.items()) for op, args in spec.items())


def build_prompt(state, describe, model_doc, names, k, eps, max_feedback=12):
    target = state.target
    concl = "\n".join(f"- {c}: {'BROKEN' if c in state.broken else 'unbroken'}" + ("   <- TARGET" if c == target else "")
                      for c in state.conclusions)
    # parents: reference + up to 2 passing candidates that flipped most (target first)
    passed = [(h["archive_index"], h["flipped"]) for h in state.history if h.get("passed")]
    passed.sort(key=lambda t: ((target in t[1]) if target else 0, len(t[1])), reverse=True)
    idx = [0] + [i for i, _ in passed[:2]]
    models = "\n".join(f"parent {i}{' (reference)' if i == 0 else ''}:\n{describe(state.archive[i])}" for i in idx)
    ok = [json.dumps({"parent": h["parent"], "program": h["program"], "passed": True, "flipped": h["flipped"]})
          for h in state.history if h.get("passed")][-max_feedback:]
    bad = [json.dumps({"program": h["program"], "passed": False,
                       "reason": "invalid program" if not h.get("valid", True) else "failed epsilon test"})
           for h in state.history if "program" in h and not h["passed"]][-max_feedback:]
    goal = (f"the target conclusion {target}" if target else "as many of the reference model's conclusions as possible")
    user = f"""{model_doc}
Features: {', '.join(f'[{j}] {n}' for j, n in enumerate(names))}

Candidate parents you may edit:
{models}

Conclusions of the reference model:
{concl}
Key format: top1:j = feature j has the largest importance (variance of g_j under standardized inputs); order:a>b = importance(a) >= importance(b); sign:j+ / sign:j- = monotone direction of feature j.

Command language (program = list of 1..3 commands, each a JSON object with key "op", e.g. {{"op": "scale_shape", "feature": 2, "factor": 0.9}}):
{_ops_text(state.ops)}

Recent outcomes:
{chr(10).join(ok + bad) if ok or bad else '(none yet)'}

Propose exactly {k} edits. Return JSON:
{{"proposals": [{{"parent": <int, one of {idx}>, "intent": {{"target": "<conclusion key>", "reduce": [<features whose importance should fall>], "increase": [<features whose importance should rise>], "rationale": "<one sentence>"}}, "program": [<commands>]}}]}}"""
    return SYSTEM.format(eps=100 * eps, goal=goal), user


def make_propose(client, describe, model_doc, names, k, eps, log=None):
    """Returns propose(state, rng) for core.run_search. log: list collecting intents."""
    def propose(state, rng):
        system, user = build_prompt(state, describe, model_doc, names, k, eps)
        items = llm.parse(client(system, user), len(state.archive))
        if log is not None:
            log.extend({"intent": it[2], "program": it[1]} for it in items)
        return [(parent, prog) for parent, prog, _ in items]
    return propose


NAM_DOC = ("Model: y = sum_j g_j(x_j) + b; each feature j has hidden units: "
           "g_j(x) = sum_u V[j,u]*act_u(W[j,u]*x + C[j,u]). Inputs are standardized (mean 0, sd 1).")
