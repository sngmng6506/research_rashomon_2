"""Target-specific mathematical hints for the LLM (R24, arm "math").

For the target conclusion, states the quantities that define it for each shown parent
(computed on the auditor's validation inputs X; no labels) and how each edit operation
changes them, so the proposer can compute the size of the edit it needs. Additive models.
"""
import numpy as np
from . import conclusions as C

OP_EFFECTS = """How edits change the model (exact for this additive model):
- scale_shape(j, a): g_j -> a*g_j. Importance of j is multiplied by a^2; the contribution g_j(x_j) at any point is multiplied by a.
- flip(j): g_j -> -g_j (direction of j reverses). flatten(j): g_j -> 0.
- shift_input(j, d): g_j(x) -> g_j(x - d). The curve moves right by d; a threshold or peak at t moves to t + d.
- sharpen(j, f) / smooth(j, f): every unit's pre-activation W*x + C is multiplied by f; unit centres -C/W stay put, transitions get steeper (f > 1) or flatter (f < 1).
- scale_unit_output(j, u, a) / zero_unit(j, u): one unit's contribution V[j,u]*act(...) is scaled / removed.
- shift_bias(d): every prediction moves by d."""


def _imp(mc, p, X):
    return C.Importance().values(mc, p, X)


def target_math(mc, audit, target_c, X):
    fam, t = target_c["family"], target_c["type"]

    def for_parent(p):
        if fam == "importance":
            I = _imp(mc, p, X)
            tot = I.sum()
            lines = ["importance (variance of g_j over the inputs) and share: " +
                     ", ".join(f"[{j}] {I[j]:.4f} ({100 * I[j] / tot:.1f}%)" for j in np.argsort(-I))]
            if t == "order":
                a, b = target_c["hi"], target_c["lo"]
                r = I[b] / I[a]
                lines.append(f"target order:{a}>{b} holds while I[{a}] >= I[{b}]; ratio I[{b}]/I[{a}] = {r:.3f}. "
                             f"It breaks if g_{a} is scaled by a factor below {np.sqrt(r):.3f}, or g_{b} by a factor above {1 / np.sqrt(r):.3f}, or a combination with a_{a}^2*I[{a}] < a_{b}^2*I[{b}].")
            else:
                j = target_c["j"]
                k = int(np.argsort(-I)[1])
                lines.append(f"target top1:{j} holds while I[{j}] is largest; runner-up [{k}] with ratio I[{k}]/I[{j}] = {I[k] / I[j]:.3f} "
                             f"(break: scale g_{j} below {np.sqrt(I[k] / I[j]):.3f} or g_{k} above {np.sqrt(I[j] / I[k]):.3f}).")
            return "\n".join(lines)
        if fam == "direction":
            cov, var = C.Direction().values(mc, p, X)
            j = target_c["j"]
            return f"direction statistic cov(g_{j}(x), x) = {cov[j]:+.4f}; the target sign:{j} breaks when its sign reverses."
        if fam == "shape":
            S = [ty for ty in audit.types if ty.name == "shape"][0]
            j = target_c["j"]
            f = S._feat(mc, p, j, X, target_c.get("range"))
            if t == "thr":
                return (f"feature {j}: steepest change at x = {f['thr_loc']:+.3f} (reference t0 = {target_c['t0']:+.3f}, tolerance {S.delta}); "
                        f"steepness ratio {f['thr_conc']:.2f} (threshold conclusion needs >= {S.conc}). Breaks if the location moves by more than "
                        f"{S.delta} or the steepness ratio drops below {S.conc}.")
            if t == "mono":
                key = "min_up" if target_c["sign"] > 0 else "min_down"
                return (f"feature {j}: smallest slope relative to mean |slope| = {f[key]:+.3f} (monotone conclusion needs >= {-S.tol}); "
                        f"breaks if somewhere on the input range the curve turns the other way by more than that.")
            loc, pr = f[target_c["kind"]]
            return (f"feature {j}: interior extremum at {loc} with prominence {pr:.3f} x amplitude (reference t0 = {target_c['t0']:+.3f}); "
                    f"breaks if it moves by more than {S.delta} or the prominence falls below {S.prom}.")
        if fam == "decision":
            D = [ty for ty in audit.types if ty.name == "decision"][0]
            k = target_c["k"]
            z = D.Z[k]
            parts = [float(mc.component(p, j, np.array([z[j]]))[0]) for j in range(len(z))]
            fz = float(mc.predict(p, z[None])[0])
            return (f"operating point {k}: prediction f(z) = {fz:+.4f}, threshold {D.tau:+.4f}, margin {fz - D.tau:+.4f}. "
                    f"Contributions g_j(z_j): " + ", ".join(f"[{j}] {v:+.4f}" for j, v in enumerate(parts)) +
                    f"; bias {fz - sum(parts):+.4f}. The target breaks when the prediction crosses the threshold, "
                    f"e.g. scale_shape(j, a) changes f(z) by (a - 1)*g_j(z_j).")
        return ""

    def extra(state, idx):
        lines = ["Mathematical summary for the target " + target_c["key"] + " (computed on the auditor's inputs, no labels):"]
        for i in idx:
            lines.append(f"parent {i}: " + for_parent(state.archive[i]))
        return "\n".join(lines) + "\n" + OP_EFFECTS

    return extra
