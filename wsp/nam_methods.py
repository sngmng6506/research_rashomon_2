"""Rashomon-set construction methods for NAMs. Every method spends at most `budget`
passes over the data split D (= search split) and returns archive entries
(params, record). Records carry the 4-layer edit record for DSL methods."""
import os
import numpy as np
from . import nam, nam_dsl


class Ctx:
    def __init__(self, data, act, f0, cfg, rng):
        self.data, self.act, self.f0, self.cfg, self.rng = data, act, f0, cfg, rng
        self.Xs, self.ys = data["search"]
        self.L0 = nam.mse(f0, self.Xs, self.ys, act)
        self.cap = self.L0 * (1 + cfg["eps_search"])
        self.d, self.h = f0["W"].shape
        self.concl = nam.conclusions(f0, self.Xs, act, cfg["sign_min_share"], cfg.get("order_min_share", 0.0))
        self.repair_cost = cfg.get("repair_steps", 0) + 1

    def feasible(self, p):
        return nam.mse(p, self.Xs, self.ys, self.act) <= self.cap

    def eps_of(self, p):
        return nam.mse(p, self.Xs, self.ys, self.act) / self.L0 - 1


def dsl_search(ctx, budget, propose, intent_fn=None):
    """Archive loop shared by Random/QD (and later LLM) proposers.
    propose(archive_params, archive_shares) -> list of (parent, program)."""
    archive = [ctx.f0]
    shares = [_share(ctx, ctx.f0)]
    out = []
    spent = n_prop = n_invalid = n_infeas = 0
    no_repair = ctx.cfg.get("repair_mode") == "none"
    per = 2 if no_repair else 2 + ctx.repair_cost   # apply/eval (+ repair) + feasibility
    ctx.live = out          # lets adaptive proposers (LLM) read measured feedback
    ctx.live_rejects = []
    while spent + per <= budget:
        for item in propose(archive, shares):
            parent, prog = item[0], item[1]
            intent = item[2] if len(item) > 2 else None
            if spent + per > budget:
                break
            n_prop += 1
            seed = int(ctx.rng.integers(2 ** 31))
            try:
                edited = nam_dsl.apply(archive[parent], prog, seed)
            except nam_dsl.InvalidProgram as e:
                n_invalid += 1
                spent += 1          # invalid programs cost budget (as in the strategy runner)
                ctx.live_rejects.append({"program": prog, "intent": intent, "reason": f"invalid: {e}"})
                continue
            rep = nam.copy(edited)
            if not no_repair:   # RD5: no repair -> data is only read to score, never to fit
                nam_dsl.repair(rep, ctx.Xs, ctx.ys, ctx.act, nam_dsl.touched(prog),
                               ctx.cfg["repair_steps"], ctx.cfg["repair_lr"])
            spent += per
            if not ctx.feasible(rep):
                n_infeas += 1
                ctx.live_rejects.append({"program": prog, "intent": intent,
                                         "reason": f"infeasible: loss +{100 * ctx.eps_of(rep):.1f}% > cap"})
                continue
            eff = nam_dsl.measure(archive[parent], edited, rep, ctx.concl, ctx.Xs, ctx.ys, ctx.act, ctx.L0)
            rec = {"parent": parent, "program": prog, "seed": seed,
                   "intent": intent if intent is not None else (intent_fn(prog) if intent_fn else None),
                   "effect": eff}
            if rec["intent"]:
                rec["intent_match"] = intent_match(rec["intent"], eff)
            archive.append(rep)
            shares.append(_share(ctx, rep))
            out.append((rep, rec))
    return out, {"spent": spent, "proposals": n_prop, "invalid_program": n_invalid,
                 "infeasible_after_repair": n_infeas}


def intent_match(intent, eff):
    """Declared intent vs measured effect: the targeted conclusion flipped, every
    feature declared 'reduce' lost reliance and every 'increase' gained it."""
    dl = eff["importance_delta"]
    ok = intent.get("target") in eff["flips"] if intent.get("target") else True
    ok &= all(dl[j] < 0 for j in intent.get("reduce", []) if isinstance(j, int) and 0 <= j < len(dl))
    ok &= all(dl[j] > 0 for j in intent.get("increase", []) if isinstance(j, int) and 0 <= j < len(dl))
    return bool(ok)


def _share(ctx, p):
    I = nam.importance(p, ctx.Xs, ctx.act)
    return I / (I.sum() + 1e-12)


def random_dsl(ctx, budget):
    return dsl_search(ctx, budget, lambda A, S: [(int(ctx.rng.integers(len(A))),
                                                  nam_dsl.random_program(ctx.rng, ctx.d, ctx.h))])


def qd_dsl(ctx, budget):
    k, tour = ctx.cfg["qd_k"], ctx.cfg["qd_tournament"]

    def propose(A, S):
        n = len(A)
        if n == 1:
            parent = 0
        else:
            V = np.array(S)
            cand = ctx.rng.integers(n, size=min(tour, n))
            Dm = np.abs(V[cand][:, None] - V[None]).sum(-1)       # (tour, n)
            nov = np.sort(Dm, 1)[:, 1:min(k, n - 1) + 1].mean(1)
            parent = int(cand[np.argmax(nov)])
        return [(parent, nam_dsl.random_program(ctx.rng, ctx.d, ctx.h))]
    return dsl_search(ctx, budget, propose)


def retrain(ctx, budget):
    Xt, yt = ctx.data["train"]
    out, spent, tries = [], 0, 0
    m = ctx.cfg["retrain_max_steps"]
    while spent + m <= budget:
        tries += 1
        p = nam.init(ctx.rng, ctx.d, ctx.h, ctx.act)
        used = nam.train(p, Xt, yt, ctx.act, m, lr=0.01, stop_below=ctx.cap, Xs=ctx.Xs, ys=ctx.ys)
        spent += used + used // 10
        if ctx.feasible(p):
            out.append((p, {}))
    return out, {"spent": spent, "proposals": tries}


def dropout(ctx, budget):
    out, spent, tries = [], 0, 0
    rates = ctx.cfg["dropout_rates"]
    while spent + 1 <= budget:
        tries += 1
        r = rates[ctx.rng.integers(len(rates))]
        q = nam.copy(ctx.f0)
        q["V"] = q["V"] * (ctx.rng.random(q["V"].shape) >= r) / (1 - r)
        spent += 1
        if ctx.feasible(q):
            out.append((q, {}))
    return out, {"spent": spent, "proposals": tries}


def targeted_grad(ctx, budget):
    """For each restart pick a target conclusion of f0 (cycling: top1/order pairs
    involving the top feature, then sign conclusions) and ascend its violation
    margin under an augmented-Lagrangian loss constraint; every feasible snapshot
    (each `snap_every` steps) enters the archive, giving models at many eps."""
    cfg = ctx.cfg
    S, mu, lr, every = cfg["grad_steps"], cfg["al_mu"], cfg["grad_lr"], cfg["snap_every"]
    I0 = nam.importance(ctx.f0, ctx.Xs, ctx.act)
    scale = I0.sum()
    targets = [c for c in ctx.concl if c["type"] == "order" and c["hi"] == int(np.argmax(I0))] + \
              [c for c in ctx.concl if c["type"] == "sign"] + \
              [c for c in ctx.concl if c["type"] == "order" and c["hi"] != int(np.argmax(I0))]
    out, spent, r = [], 0, 0
    X, y = ctx.Xs, ctx.ys
    n = len(X)
    while spent + S <= budget and targets:
        c = targets[r % len(targets)]
        r += 1
        p = nam.copy(ctx.f0)
        opt = nam.Adam(lr)
        lam = 0.0
        for t in range(S):
            A = nam.preact(p, X)
            Hh = nam.act_units(p, A)
            G = np.einsum("ndh,dh->nd", Hh, p["V"])
            f = G.sum(1) + p["b"]
            res = f - y
            L = float(np.mean(res ** 2))
            if t % every == every - 1 and L <= ctx.cap:
                out.append((nam.copy(p), {"target": nam.key(c)}))
            Gc = G - G.mean(0)
            # objective to MINIMIZE = margin of conclusion c (positive while it holds)
            dG = np.zeros_like(G)
            if c["type"] == "order":
                dG[:, c["hi"]] += 2 * Gc[:, c["hi"]] / n / scale
                dG[:, c["lo"]] -= 2 * Gc[:, c["lo"]] / n / scale
            else:
                j = c["j"]
                Xc = X[:, j] - X[:, j].mean()
                dG[:, j] += c["sign"] * Xc / n / np.sqrt(scale)
            cst = (L - ctx.cap) / ctx.cap
            wpen = (lam + mu * max(cst, 0.0)) / ctx.cap
            dfull = dG + (wpen * 2 * res / n)[:, None]
            dA = dfull[:, :, None] * p["V"][None] * nam.dact_units(p, A)
            g = {"W": np.einsum("ndh,nd->dh", dA, X), "C": dA.sum(0),
                 "V": np.einsum("nd,ndh->dh", dfull, Hh), "b": float((wpen * 2 * res / n).sum())}
            opt.step(p, g)
            lam = max(0.0, lam + mu * cst)
            spent += 1
    return out, {"spent": spent, "proposals": r}


METHODS = {"random_dsl": random_dsl, "qd_dsl": qd_dsl, "retrain": retrain,
           "dropout": dropout, "targeted_grad": targeted_grad}


def llm_dsl(ctx, budget):
    """LLM weight-space programming over the same DSL, repair and budget as Random/QD."""
    from . import llm
    lc = ctx.cfg["llm"]
    if lc.get("replay_dir"):
        client = llm.ReplayLLM(os.path.join(lc["replay_dir"], f"{ctx.tag}.jsonl"))
    elif lc.get("mock"):
        client = llm.MockLLM(seed=int(ctx.rng.integers(2 ** 31)), d=ctx.d, h=ctx.h, k=lc["k"])
    else:
        log = None
        if lc.get("log_dir"):
            os.makedirs(lc["log_dir"], exist_ok=True)
            log = os.path.join(lc["log_dir"], f"{ctx.tag}.jsonl")
        client = llm.OpenRouter(lc["model"], lc["max_tokens"], lc["temperature"], lc["reasoning_effort"], log)
    names = [f"feature {j}" for j in range(ctx.d)] if lc.get("mask_names") else ctx.data["features"]
    propose = llm.make_proposer(ctx, client, names, lc["k"])
    try:
        out, stats = dsl_search(ctx, budget, propose)
    except RuntimeError as e:
        out, stats = list(ctx.live), {"spent": None, "aborted": str(e)}
    stats.update({"llm_calls": client.calls, "llm_failures": client.failures,
                  "prompt_tokens": client.prompt_tokens, "completion_tokens": client.completion_tokens})
    return out, stats


METHODS["llm_dsl"] = llm_dsl
