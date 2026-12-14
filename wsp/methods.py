"""Discovery methods. Every method spends at most `budget` passes (one full-batch
forward or forward+backward over a 2000-row split) and returns an archive of
candidate models that were feasible on the search split.

Q-free methods never touch Q. Q-aware methods use only q_audit during search.
"""
import numpy as np
from . import mlp, dsl, metrics


class Ctx:
    def __init__(self, data, activation, f0, cfg, rng):
        self.data, self.act, self.f0, self.cfg, self.rng = data, activation, f0, cfg, rng
        self.Xs, self.ys = data["search"]
        self.cap = mlp.mse(f0, self.Xs, self.ys, activation) * (1 + cfg.get("eps_search_rel", cfg["eps_rel"]))
        self.H, self.d = f0["W1"].shape

    def feasible(self, p):
        return mlp.mse(p, self.Xs, self.ys, self.act) <= self.cap


# ---------------------------------------------------------------- DSL search
def dsl_search(ctx, budget, propose):
    """Generic archive loop shared by Random-DSL, QD-DSL and (later) LLM-WSP.
    propose(archive, descs) -> list of (parent_index, program); index 0 is f0."""
    cfg = ctx.cfg
    archive = [ctx.f0]
    meta = [{"parent": None, "program": None}]
    descs = [metrics.t_rel(ctx.f0, ctx.Xs, ctx.act)]
    spent, n_prop, n_invalid, n_infeasible = 0, 0, 0, 0
    per = cfg["repair_steps"] + 3  # apply-eval + repair + feasibility check
    while spent + per <= budget:
        for parent, prog in propose(archive, descs):
            if spent + per > budget:
                break
            n_prop += 1
            try:
                q = dsl.apply(archive[parent], prog, ctx.rng, ctx.act)
            except dsl.InvalidProgram:
                n_invalid += 1
                continue
            spent += dsl.repair(q, ctx.Xs, ctx.ys, ctx.act, cfg["repair_steps"], cfg["repair_lr"]) + 1
            if ctx.feasible(q):
                archive.append(q)
                meta.append({"parent": parent, "program": prog})
                descs.append(metrics.t_rel(q, ctx.Xs, ctx.act))
            else:
                n_infeasible += 1
    stats = {"spent": spent, "proposals": n_prop, "invalid_program": n_invalid,
             "infeasible_after_repair": n_infeasible}
    return archive[1:], meta[1:], stats


def random_dsl(ctx, budget):
    def propose(archive, descs):
        return [(int(ctx.rng.integers(len(archive))), dsl.random_program(ctx.rng, ctx.H, ctx.d))]
    return dsl_search(ctx, budget, propose)


def qd_dsl(ctx, budget):
    """Novelty search over the same DSL: tournament parent selection by novelty of
    the Q-free reliance descriptor (mean L1 distance to k nearest archive members)."""
    k, tour = ctx.cfg["qd_k"], ctx.cfg["qd_tournament"]

    def propose(archive, descs):
        n = len(archive)
        if n == 1:
            parent = 0
        else:
            Dm = metrics.pdist_l1(np.array(descs))
            kk = min(k, n - 1)
            nov = np.sort(Dm, axis=1)[:, 1:kk + 1].mean(1)
            cand = ctx.rng.integers(n, size=min(tour, n))
            parent = int(cand[np.argmax(nov[cand])])
        return [(parent, dsl.random_program(ctx.rng, ctx.H, ctx.d))]
    return dsl_search(ctx, budget, propose)


# ---------------------------------------------------------------- Q-free numerical
def retrain(ctx, budget):
    """Independent re-initialisations trained on the train split (classic Rashomon
    sampling). Early stop once feasible on the search split."""
    Xt, yt = ctx.data["train"]
    arch, spent, tries = [], 0, 0
    max_steps = ctx.cfg["retrain_max_steps"]
    while spent + max_steps <= budget:
        tries += 1
        p = mlp.init(ctx.rng, ctx.d, ctx.H, ctx.act)
        used = mlp.train(p, Xt, yt, ctx.act, max_steps, lr=0.01,
                         stop_below=ctx.cap, Xs=ctx.Xs, ys=ctx.ys)
        spent += used + used // 10
        if ctx.feasible(p):
            arch.append(p)
    return arch, [{}] * len(arch), {"spent": spent, "proposals": tries}


def dropout(ctx, budget):
    """Dropout-style Rashomon exploration: random hidden-unit masks on f0 with
    inverse scaling, no repair; keep feasible ones."""
    arch, spent, tries = [], 0, 0
    while spent + 1 <= budget:
        tries += 1
        rate = ctx.cfg["dropout_rates"][ctx.rng.integers(len(ctx.cfg["dropout_rates"]))]
        q = mlp.copy(ctx.f0)
        keep = ctx.rng.random(ctx.H) >= rate
        q["w2"] = q["w2"] * keep / (1 - rate)
        spent += 1
        if ctx.feasible(q):
            arch.append(q)
    return arch, [{}] * len(arch), {"spent": spent, "proposals": tries}


# ---------------------------------------------------------------- Q-aware gradient
def diverse_gradient(ctx, budget, K, keys=("W1", "b1", "w2", "b2")):
    """K models started near f0, jointly maximizing mean pairwise squared prediction
    distance on q_audit, each constrained to search loss <= cap by an augmented
    Lagrangian. K=2 is the pair (diameter) search; K=4 is the ensemble
    (DivDis-style) search. Keeps the best all-feasible snapshot of each restart."""
    cfg = ctx.cfg
    Xq = ctx.data["q_audit"][0]
    s2 = ctx.data["s"] ** 2
    steps, mu = cfg["grad_steps"], cfg["al_mu"]
    per_step = 2 * K
    arch, spent, restarts = [], 0, 0
    while spent + steps * per_step <= budget:
        restarts += 1
        P = []
        for _ in range(K):
            q = mlp.copy(ctx.f0)
            for kk in keys:
                if isinstance(q[kk], np.ndarray):
                    q[kk] = q[kk] + cfg["grad_init_noise"] * ctx.rng.normal(size=q[kk].shape) * (np.std(q[kk]) + 1e-8)
            P.append(q)
        opts = [mlp.Adam(cfg["grad_lr"]) for _ in range(K)]
        lam = np.zeros(K)
        best, best_obj = None, -np.inf
        for t in range(steps):
            preds = [mlp.forward(q, Xq, ctx.act) for q in P]
            mean_pred = np.mean(preds, axis=0)
            obj = np.mean([np.mean((pr - mean_pred) ** 2) for pr in preds]) / s2
            lg = [mlp.loss_grad(q, ctx.Xs, ctx.ys, ctx.act) for q in P]
            losses = [L for L, _ in lg]
            # snapshot the parameters whose losses were just checked, before stepping
            if all(L <= ctx.cap for L in losses) and obj > best_obj:
                best_obj, best = obj, [mlp.copy(q) for q in P]
            for k_, q in enumerate(P):
                L, gL = lg[k_]
                c = (L - ctx.cap) / ctx.cap
                wpen = (lam[k_] + mu * max(c, 0.0)) / ctx.cap
                # gradient of -(1/K) * mean_x (f_k - mean)^2 / s2 w.r.t. f_k
                dout = -2.0 * (preds[k_] - mean_pred) / (len(Xq) * K * s2)
                gD = mlp.backward(q, Xq, dout, ctx.act)
                g = {kk: (wpen * gL[kk] + gD[kk]) if kk in keys else 0.0 * gL[kk] for kk in q}
                opts[k_].step(q, g)
                lam[k_] = max(0.0, lam[k_] + mu * c)
            spent += per_step
        if best is not None:
            arch.extend([q for q in best if ctx.feasible(q)])
    return arch, [{}] * len(arch), {"spent": spent, "proposals": restarts}


METHODS = {
    "random_dsl": (random_dsl, "Q-free"),
    "qd_dsl": (qd_dsl, "Q-free"),
    "retrain": (retrain, "Q-free"),
    "dropout": (dropout, "Q-free"),
    "pair_grad": (lambda c, b: diverse_gradient(c, b, 2), "Q-aware"),
    "ens_grad": (lambda c, b: diverse_gradient(c, b, 4), "Q-aware"),
}
