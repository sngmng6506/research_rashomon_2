"""Synthetic benchmarks for step 1.

Each benchmark returns P samples (X, y) and Q samples X. Q keeps every feature's
marginal but breaks the coupling between redundant features, so functions that
use different members of a redundant group agree on P and disagree on Q.

  linear    : two correlated pairs (rho=.95), linear target; T3 oracle applies.
  nonlinear : redundant features are different nonlinear maps of one latent.
  control   : independent features, no redundancy; Q has the same law as P.
"""
import numpy as np

D = 6
FEATURES = {
    "linear": ["x1 (pair A)", "x2 (pair A, corr .95 with x1)", "x3 (pair B)",
               "x4 (pair B, corr .95 with x3)", "x5", "x6 (irrelevant)"],
    "nonlinear": ["z1 + noise", "2 tanh(z1) + noise", "z2 + noise",
                  "exp(z2/2) + noise", "z3", "irrelevant noise"],
    "control": ["x1", "x2", "x3", "x4 (irrelevant)", "x5 (irrelevant)", "x6 (irrelevant)"],
    "triple": ["z1 + noise", "2 tanh(z1) + noise", "z1^3/3 + noise", "z2 + noise", "z3", "irrelevant noise"],
}


def _corr_pair(rng, n, rho):
    a = rng.normal(size=n)
    b = rho * a + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
    return a, b


def _linear(rng, n, q):
    if q:
        X = rng.normal(size=(n, D))
    else:
        x1, x2 = _corr_pair(rng, n, 0.95)
        x3, x4 = _corr_pair(rng, n, 0.95)
        X = np.column_stack([x1, x2, x3, x4, rng.normal(size=n), rng.normal(size=n)])
    y = X[:, 0] + X[:, 2] + 0.5 * X[:, 4] + 0.5 * rng.normal(size=n)
    return X, y


def _nonlinear(rng, n, q):
    z1, z2, z3 = rng.normal(size=(3, n))
    z1b, z2b = (rng.normal(size=(2, n)) if q else (z1, z2))
    e = lambda: 0.1 * rng.normal(size=n)
    X = np.column_stack([z1 + e(), 2 * np.tanh(z1b) + e(), z2 + e(),
                         np.exp(0.5 * z2b) + e(), z3, rng.normal(size=n)])
    y = np.sin(1.5 * z1) + 0.5 * z2 + 0.3 * z3 + 0.3 * rng.normal(size=n)
    return X, y


def _control(rng, n, q):
    X = rng.normal(size=(n, D))
    y = np.sin(1.5 * X[:, 0]) + 0.5 * X[:, 1] + 0.3 * X[:, 2] + 0.3 * rng.normal(size=n)
    return X, y


def _triple(rng, n, q):
    """Three features carry the same latent through different maps (R16 transfer benchmark)."""
    z1, z2, z3 = rng.normal(size=(3, n))
    e = lambda: 0.1 * rng.normal(size=n)
    X = np.column_stack([z1 + e(), 2 * np.tanh(z1) + e(), z1 ** 3 / 3 + e(), z2 + e(), z3, rng.normal(size=n)])
    y = np.sin(1.5 * z1) + 0.5 * z2 + 0.3 * z3 + 0.3 * rng.normal(size=n)
    return X, y


GEN = {"linear": _linear, "nonlinear": _nonlinear, "control": _control, "triple": _triple}


def _interact(rng, n, q):
    """Independent features with a pairwise interaction (R27 MLP benchmark): partial dependence of x0, x1
    keeps their main effects but hides the product term."""
    X = rng.normal(size=(n, D))
    y = 0.6 * X[:, 0] + 0.6 * X[:, 1] + 0.8 * X[:, 0] * X[:, 1] + 0.4 * np.sin(2 * X[:, 2]) + 0.2 * X[:, 3] + 0.3 * rng.normal(size=n)
    return X, y


FEATURES["interact"] = ["x0", "x1 (interacts with x0)", "x2 (sine)", "x3 (weak)", "x4 (irrelevant)", "x5 (irrelevant)"]
GEN["interact"] = _interact


def make(name, seed, n):
    """Returns dict of splits. P splits: train, search, val. Q splits: q_audit (used
    during search by Q-aware methods only), q_test (final evaluation only).
    Features are standardized with train statistics."""
    rng = np.random.default_rng(seed)
    g = GEN[name]
    out = {}
    for split in ["train", "search", "val"]:
        out[split] = g(rng, n, False)
    for split in ["q_audit", "q_test"]:
        out[split] = (g(rng, n, True)[0], None)
    mu, sd = out["train"][0].mean(0), out["train"][0].std(0)
    for k, (X, y) in list(out.items()):
        out[k] = ((X - mu) / sd, y)
    out["s"] = float(out["train"][1].std())
    out["features"] = FEATURES[name]
    return out
