"""Neural Additive Model in numpy: f(x) = sum_j g_j(x_j) + b,
g_j(x) = sum_k V[j,k] * act_{A[j,k]}(W[j,k] * x + C[j,k]).
Params: dict W, C, V of shape (d, h), scalar b, and A (d, h) integer activation
ids (one activation per hidden unit; editable, not trained by gradient).
The `a` argument of the functions below is kept for call compatibility and ignored:
activations come from p["A"]."""
import numpy as np
from .mlp import act as _act, dact as _dact, Adam

ACTS = ["tanh", "relu", "gelu", "silu"]


def init(rng, d, h, activation):
    return {"W": rng.normal(0, 1.0, (d, h)), "C": rng.normal(0, 1.0, (d, h)),
            "V": rng.normal(0, 1.0 / np.sqrt(h * d), (d, h)), "b": 0.0,
            "A": np.full((d, h), ACTS.index(activation), dtype=int)}


def act_units(p, Z):
    """Apply each unit's activation to pre-activations Z (n, d, h)."""
    out = np.empty_like(Z)
    for m, name in enumerate(ACTS):
        mask = p["A"] == m
        if mask.any():
            out[:, mask] = _act(name, Z[:, mask])
    return out


def dact_units(p, Z):
    out = np.empty_like(Z)
    for m, name in enumerate(ACTS):
        mask = p["A"] == m
        if mask.any():
            out[:, mask] = _dact(name, Z[:, mask])
    return out


def preact(p, X):
    return X[:, :, None] * p["W"][None] + p["C"][None]


def copy(p):
    return {k: (v.copy() if isinstance(v, np.ndarray) else float(v)) for k, v in p.items()}


def hidden(p, X, a=None):
    """(n, d, h) hidden activations."""
    return act_units(p, preact(p, X))


def shapes(p, X, a):
    """(n, d) per-feature contributions g_j(x_j)."""
    return np.einsum("ndh,dh->nd", hidden(p, X, a), p["V"])


def forward(p, X, a):
    return shapes(p, X, a).sum(1) + p["b"]


def mse(p, X, y, a):
    r = forward(p, X, a) - y
    return float(np.mean(r * r))


def backward(p, X, dout, a=None):
    Z = preact(p, X)
    H = act_units(p, Z)
    dA = dout[:, None, None] * p["V"][None] * dact_units(p, Z)
    return {"W": np.einsum("ndh,nd->dh", dA, X), "C": dA.sum(0),
            "V": np.einsum("n,ndh->dh", dout, H), "b": float(dout.sum())}


def loss_grad(p, X, y, a):
    r = forward(p, X, a) - y
    return float(np.mean(r * r)), backward(p, X, 2.0 * r / len(y), a)


def train(p, X, y, a, steps, lr=0.01, mask=None, stop_below=None, Xs=None, ys=None):
    """Full-batch Adam. mask: optional dict of arrays (same shape as params) or
    per-feature boolean vector `features` limiting which subnets are updated."""
    opt = Adam(lr)
    for t in range(steps):
        _, g = loss_grad(p, X, y, a)
        if mask is not None:
            for k in ("W", "C", "V"):
                g[k] = g[k] * mask[:, None]
        opt.step(p, g)
        if stop_below is not None and t % 10 == 9 and mse(p, Xs, ys, a) <= stop_below:
            return t + 1
    return steps


# ---------------------------------------------------------------- conclusions
def importance(p, X, a):
    """Variance of each shape function on X (standard additive-model importance)."""
    return shapes(p, X, a).var(0)


def direction(p, X, a):
    """Covariance of g_j(x_j) with x_j: sign gives the monotone direction."""
    G = shapes(p, X, a)
    Gc, Xc = G - G.mean(0), X - X.mean(0)
    return (Gc * Xc).mean(0)


def conclusions(p, X, a, min_share=0.05, order_min_share=0.0):
    """Conclusions of a reference model to be tested over the Rashomon set:
    pairwise importance orders (all pairs), top-1 feature, and monotone direction
    of each feature with importance share >= min_share."""
    I = importance(p, X, a)
    s = direction(p, X, a)
    share = I / I.sum()
    d = len(I)
    C = [{"type": "top1", "j": int(np.argmax(I))}]
    for j in range(d):
        for k in range(d):
            if j < k and min(share[j], share[k]) >= order_min_share:
                hi, lo = (j, k) if I[j] >= I[k] else (k, j)
                C.append({"type": "order", "hi": hi, "lo": lo})
    for j in range(d):
        if share[j] >= min_share:
            C.append({"type": "sign", "j": j, "sign": int(np.sign(s[j]))})
    return C


def holds(c, I, s):
    if c["type"] == "top1":
        return int(np.argmax(I)) == c["j"]
    if c["type"] == "order":
        return I[c["hi"]] >= I[c["lo"]]
    return np.sign(s[c["j"]]) == c["sign"]


def key(c):
    if c["type"] == "top1":
        return f"top1:{c['j']}"
    if c["type"] == "order":
        return f"order:{c['hi']}>{c['lo']}"
    return f"sign:{c['j']}{'+' if c['sign'] > 0 else '-'}"
