"""One-hidden-layer MLP in numpy with analytic gradients.

Parameters are a dict: W1 (H,d), b1 (H,), w2 (H,), b2 (scalar float).
f(x) = w2 . act(W1 x + b1) + b2
"""
import numpy as np

SQ2PI = np.sqrt(2.0 / np.pi)


def act(name, a):
    if name == "linear":
        return a
    if name == "relu":
        return np.maximum(a, 0.0)
    if name == "tanh":
        return np.tanh(a)
    if name == "gelu":  # tanh approximation
        return 0.5 * a * (1.0 + np.tanh(SQ2PI * (a + 0.044715 * a ** 3)))
    if name == "silu":
        return a / (1.0 + np.exp(-a))
    raise ValueError(name)


def dact(name, a):
    if name == "linear":
        return np.ones_like(a)
    if name == "relu":
        return (a > 0).astype(a.dtype)
    if name == "tanh":
        return 1.0 - np.tanh(a) ** 2
    if name == "gelu":
        u = SQ2PI * (a + 0.044715 * a ** 3)
        t = np.tanh(u)
        du = SQ2PI * (1.0 + 3 * 0.044715 * a ** 2)
        return 0.5 * (1.0 + t) + 0.5 * a * (1.0 - t ** 2) * du
    if name == "silu":
        s = 1.0 / (1.0 + np.exp(-a))
        return s * (1.0 + a * (1.0 - s))
    raise ValueError(name)


def init(rng, d, H, activation):
    scale = np.sqrt(2.0 / d) if activation == "relu" else np.sqrt(1.0 / d)
    return {
        "W1": rng.normal(0, scale, (H, d)),
        "b1": rng.normal(0, 0.1, H),
        "w2": rng.normal(0, np.sqrt(1.0 / H), H),
        "b2": 0.0,
    }


def copy(p):
    return {k: (v.copy() if isinstance(v, np.ndarray) else float(v)) for k, v in p.items()}


def hidden(p, X, activation):
    return act(activation, X @ p["W1"].T + p["b1"])


def forward(p, X, activation):
    return hidden(p, X, activation) @ p["w2"] + p["b2"]


def mse(p, X, y, activation):
    r = forward(p, X, activation) - y
    return float(np.mean(r * r))


def backward(p, X, dout, activation):
    """Gradient of sum_i dout_i * f(x_i) with respect to parameters."""
    a = X @ p["W1"].T + p["b1"]
    h = act(activation, a)
    g_w2 = h.T @ dout
    g_b2 = float(np.sum(dout))
    da = (dout[:, None] * p["w2"][None, :]) * dact(activation, a)
    return {"W1": da.T @ X, "b1": da.sum(0), "w2": g_w2, "b2": g_b2}


def loss_grad(p, X, y, activation):
    r = forward(p, X, activation) - y
    return float(np.mean(r * r)), backward(p, X, 2.0 * r / len(y), activation)


def input_grad(p, X, activation):
    """d f / d x for every row, shape (n, d)."""
    a = X @ p["W1"].T + p["b1"]
    return (dact(activation, a) * p["w2"][None, :]) @ p["W1"]


class Adam:
    def __init__(self, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self, p, g):
        self.t += 1
        for k in g:  # only parameters that have gradients (skips discrete params)
            gk = np.asarray(g[k], dtype=float)
            m = self.m.get(k, np.zeros_like(gk))
            v = self.v.get(k, np.zeros_like(gk))
            m = self.b1 * m + (1 - self.b1) * gk
            v = self.b2 * v + (1 - self.b2) * gk * gk
            self.m[k], self.v[k] = m, v
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            upd = self.lr * mh / (np.sqrt(vh) + self.eps)
            if isinstance(p[k], np.ndarray):
                p[k] -= upd
            else:
                p[k] = float(p[k] - upd)


def train(p, X, y, activation, steps, lr=0.01, stop_below=None, Xs=None, ys=None):
    """Full-batch Adam. Optional early stop when loss on (Xs, ys) <= stop_below.
    Returns number of gradient passes used."""
    opt = Adam(lr)
    for t in range(steps):
        _, g = loss_grad(p, X, y, activation)
        opt.step(p, g)
        if stop_below is not None and (t % 10 == 9):
            if mse(p, Xs, ys, activation) <= stop_below:
                return t + 1
    return steps
