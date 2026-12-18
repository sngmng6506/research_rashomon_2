"""PD-based hints, identical in form for every model class that exposes the UA-DSL (R27).

For a target conclusion and each parent shown to the proposer, computed on the auditor's
validation inputs (no labels):
  - the current margin of the conclusion (it breaks when the margin reaches <= 0; margin is the
    audit type's score) and the partial-dependence (PD) curves of the relevant features;
  - a table of probe responses: one small UA-DSL command applied to the parent, the change of the
    margin it causes, a first-order estimate of the command value that would bring the margin to 0
    (may be wrong, the response is not linear), and the typical prediction change per probe step
    under the N(0, I) prior (a label-free proxy for the loss cost).
The same table feeds the non-LLM planner, so both receive exactly the same information.
"""
import numpy as np

# op -> (argument, identity value, probe step). Shifts are probed in the + direction; a positive
# margin change reverses the estimated direction.
PROBES = {"scale_out": ("factor", 1.0, -0.1), "scale_in": ("factor", 1.0, -0.1),
          "shift_in": ("delta", 0.0, 0.1), "shift_unit": ("delta", 0.0, 0.1), "shift_bias": ("delta", 0.0, 0.1)}
RANGES = {"factor": (-3.0, 3.0), "delta": (-2.0, 2.0)}
GRID = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])


def relevant_features(mc, target_c, p, X, k_dec=3):
    t = target_c["type"]
    if t == "order":
        return [target_c["hi"], target_c["lo"]]
    if t == "top1":
        I = np.asarray(mc.importance(p, X), float)
        run = int(np.argsort(-I)[1]) if target_c["j"] == int(np.argmax(I)) else int(np.argmax(I))
        return [target_c["j"], run]
    if t == "dec":
        return [int(j) for j in np.argsort(-np.asarray(mc.importance(p, X), float))[:k_dec]]
    return [target_c["j"]]


def _probe_commands(R):
    sels = ["all"] + [f"feature:{j}" for j in R]
    cmds = []
    for s in sels:
        cmds.append(("scale_out", {"units": s}))
        cmds.append(("scale_in", {"units": s, "feature": "all"}))
        cmds.append(("shift_unit", {"units": s}))
        for j in R:
            cmds.append(("shift_in", {"units": s, "feature": j}))
    cmds.append(("shift_bias", {}))
    return cmds


def _cmd(op, base, value):
    c = {"op": op, **base}
    c[PROBES[op][0]] = value
    return c


def probe_table(mc, audit, target_c, p, f0, X):
    """Sorted list of probe responses for parent p (smallest estimated edit first)."""
    key = target_c["key"]
    m0 = audit.scores(mc, p, [target_c], X)[key]
    R = relevant_features(mc, target_c, p, X)
    rows = []
    for op, base in _probe_commands(R):
        arg, ident, step = PROBES[op]
        try:
            q = mc.apply(p, [_cmd(op, base, ident + step)], 0)
        except Exception:
            continue
        dm = audit.scores(mc, q, [target_c], X)[key] - m0
        if not np.isfinite(dm) or abs(dm) < 1e-9:
            continue
        sign = 1.0 if dm < 0 else -1.0                      # direction that lowers the margin
        k = m0 / abs(dm)                                    # probe steps to reach margin 0 (first order)
        est = ident + sign * step * k
        lo, hi = RANGES[arg]
        rms = mc.prior_rms_diff(p, q)
        rows.append({"op": op, "base": base, "arg": arg, "dm": float(dm), "steps": float(k), "est": float(est),
                     "in_range": bool(lo <= est <= hi), "rms_est": float(rms * k), "cmd": _cmd(op, base, float(est))})
    rows.sort(key=lambda r: (not r["in_range"], r["steps"]))
    return m0, R, rows


def _fmt_cmd(r):
    args = ", ".join(f"{k}={v!r}" for k, v in r["base"].items())
    return f"{r['op']}({args}{', ' if args else ''}{r['arg']}={r['est']:+.2f})"


def target_pd(mc, audit, target_c, X, f0=None, top=8):
    """Returns extra(state, idx) for llm_core.build_prompt (same hook as math_hints.target_math)."""
    def extra(state, idx):
        ref = f0 if f0 is not None else state.archive[0]
        lines = [f"Partial-dependence summary for the target {target_c['key']} (computed on the auditor's inputs, no labels). "
                 "Margin > 0: the conclusion holds; it breaks when the margin reaches <= 0."]
        for i in idx:
            p = state.archive[i]
            m0, R, rows = probe_table(mc, audit, target_c, p, ref, X)
            curves = "; ".join(f"[{j}] " + ", ".join(f"{t:+.0f}:{v:+.3f}" for t, v in zip(GRID, mc.component(p, j, GRID, X)))
                               for j in R)
            lines.append(f"parent {i}: margin {m0:+.4f}. PD effect at x = -2..2 for relevant features: {curves}")
            good = [r for r in rows if r["in_range"]][:top]
            lines.append("  probe responses (one small edit -> change of margin; 'est' = first-order estimate of the value "
                         "that reaches margin 0, may be inaccurate; rms = estimated typical prediction change, a proxy of the loss cost):")
            for r in good:
                lines.append(f"  - {_fmt_cmd(r)}: probe changed margin by {r['dm']:+.4f}, rms ~ {r['rms_est']:.3f}")
            if not good:
                lines.append("  (no single probe reaches margin 0 inside the allowed range)")
        return "\n".join(lines)
    return extra
