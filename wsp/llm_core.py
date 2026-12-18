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
        if s[0] == "units":
            return f'"all", "feature:j" or a list of unit ids in {s[1]}..{s[2]}'
        if s[0] == "feature_or_all":
            return f'int {s[1]}..{s[2]} or "all"'
        if s[0] == "choice":
            return f"one of {list(s[1])}"
        return f"float in [{s[1]}, {s[2]}]"
    return "\n".join(f"- {op}: " + ", ".join(f"{a}={arg(s)}" for a, s in args.items()) for op, args in spec.items())


MIN_SYSTEM = ("You audit a trained model by editing its weights and activation functions. Goal: among alternative models "
              "whose loss increase stays within +{eps:.0f}% of the reference, find the one with the SMALLEST loss increase that "
              "breaks the target conclusion {target}. Every tried candidate is reported with its loss increase (in %) and the "
              "conclusions it flipped; no data is shown and nothing is fitted to data. Smaller, well-aimed edits cost less. "
              "Reply with a single JSON object and nothing else.")


def build_prompt(state, describe, model_doc, names, k, eps, max_feedback=12, objective="eps", extra=None,
                 example='{"op": "scale_shape", "feature": 2, "factor": 0.9}'):
    target = state.target
    text = getattr(state, "conclusion_text", {})
    concl = "\n".join(f"- {text.get(c, c)}: {'BROKEN' if c in state.broken else 'unbroken'}" + ("   <- TARGET" if c == target else "")
                      for c in state.conclusions)
    # parents: reference + up to 2 passing candidates that flipped most (target first)
    passed = [(h["archive_index"], h["flipped"]) for h in state.history if h.get("passed")]
    passed.sort(key=lambda t: ((target in t[1]) if target else 0, len(t[1])), reverse=True)
    idx = [0] + [i for i, _ in passed[:2]]
    models = "\n".join(f"parent {i}{' (reference)' if i == 0 else ''}:\n{describe(state.archive[i])}" for i in idx)
    def lc(h):
        v = h.get("loss_change")
        return None if v is None else round(100 * v, 2)
    if objective == "min":
        ok = [json.dumps({"parent": h["parent"], "program": h["program"], "loss_increase_pct": lc(h), "passed": True,
                          "flipped": h["flipped"], "new_parent_index": h.get("archive_index")})
              for h in state.history if h.get("passed")][-max_feedback:]
        bad = [json.dumps({"program": h["program"], "passed": False,
                           **({"reason": "invalid program"} if not h.get("valid", True) else {"loss_increase_pct": lc(h)})})
               for h in state.history if "program" in h and not h["passed"]][-max_feedback:]
    else:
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
Key format (effects are measured under standardized inputs, x_j ~ N(0, 1)):
{getattr(state, "key_doc", "")}

Command language (program = list of 1..3 commands, each a JSON object with key "op", e.g. {example}):
{_ops_text(state.ops)}

Recent outcomes:
{chr(10).join(ok + bad) if ok or bad else '(none yet)'}
{("" if extra is None else chr(10) + extra(state, idx) + chr(10))}
Propose exactly {k} edits. Return JSON:
{{"proposals": [{{"parent": <int, one of {idx}>, "intent": {{"target": "<conclusion key>", "reduce": [<features whose importance should fall>], "increase": [<features whose importance should rise>], "rationale": "<one sentence>"}}, "program": [<commands>]}}]}}"""
    if objective == "min":
        return MIN_SYSTEM.format(eps=100 * eps, target=target), user
    return SYSTEM.format(eps=100 * eps, goal=goal), user


def make_propose(client, describe, model_doc, names, k, eps, log=None, objective="eps", extra=None, **kw):
    """Returns propose(state, rng) for core.run_search. log: list collecting intents."""
    def propose(state, rng):
        system, user = build_prompt(state, describe, model_doc, names, k, eps, objective=objective, extra=extra, **kw)
        items = llm.parse(client(system, user), len(state.archive))
        if log is not None:
            log.extend({"intent": it[2], "program": it[1]} for it in items)
        return [(parent, prog) for parent, prog, _ in items]
    return propose


NAM_DOC = ("Model: y = sum_j g_j(x_j) + b; each feature j has hidden units: "
           "g_j(x) = sum_u V[j,u]*act_u(W[j,u]*x + C[j,u]). Inputs are standardized (mean 0, sd 1).")
