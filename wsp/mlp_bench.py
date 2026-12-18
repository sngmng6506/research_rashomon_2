"""MLP benchmark setup for R27: data, f0 training, audit set, target selection (no LLM, no test data)."""
import numpy as np
from . import data, mlp, conclusions as C
from .mlp_class import MLPClass

DEFAULTS = {"n_per_split": 2000, "hidden": 32, "f0_steps": 6000, "f0_lr": 0.01, "activation": "tanh",
            "decision_points": 10, "decision_seed": 7}


def setup(bench, seed, P=None):
    """Train f0 on the train split only. Splits: search (validation, read-only feedback), val (test, final check)."""
    P = {**DEFAULTS, **(P or {})}
    d = data.make(bench, seed, P["n_per_split"])
    rng = np.random.default_rng(seed + 12345)
    n_feat = d["train"][0].shape[1]
    f0 = mlp.init(rng, n_feat, P["hidden"], P["activation"])
    Xtr, ytr = d["train"]
    mlp.train(f0, Xtr, ytr, P["activation"], P["f0_steps"], lr=P["f0_lr"])
    return d, f0, MLPClass(P["activation"]), P


def audit_for(mc, f0, P):
    rng = np.random.default_rng(P["decision_seed"])
    Z = rng.normal(size=(P["decision_points"], mc.n_features(f0)))
    tau = float(np.median(mc.predict(f0, np.random.default_rng(2).normal(size=(4000, Z.shape[1])))))
    return C.AuditSet([C.Importance(), C.Direction(), C.Shape(), C.Decision(Z, tau)])


TARGET_RULE = [("importance", ("order", "top1"), 1), ("direction", ("sign",), 1),
               ("shape", ("thr", "peak", "mono"), 1), ("decision", ("dec",), 2)]


def select_targets(concl, rule=TARGET_RULE):
    """Deterministic, test-blind: smallest-margin conclusions per family as declared."""
    out = []
    for fam, types, k in rule:
        cs = sorted([c for c in concl if c["family"] == fam and c["type"] in types], key=lambda c: c["margin"])
        out += cs[:k]
    return out


def target_id(bench, seed, key):
    return f"{bench}_{seed}_{key.replace(':', '').replace('>', 'gt').replace('+', 'p').replace('-', 'm')}"
