"""T3 exact two-distribution diameter for a fixed feature map (head-only class)."""
import numpy as np
from . import mlp


def features(p, X, activation):
    return np.column_stack([mlp.hidden(p, X, activation), np.ones(len(X))])


def head_diameter(p, Xs, ys, Xq, activation, cap):
    """sup over heads beta1, beta2 with search MSE <= cap of RMS_Q(f1 - f2).
    Returns (D_PQ, D_P). Raises if G_P is singular on a direction Q uses."""
    Fs, Fq = features(p, Xs, activation), features(p, Xq, activation)
    Gp = Fs.T @ Fs / len(Xs)
    Gq = Fq.T @ Fq / len(Xq)
    beta = np.linalg.lstsq(Fs, ys, rcond=None)[0]
    Lmin = float(np.mean((Fs @ beta - ys) ** 2))
    r2 = cap - Lmin
    if r2 < 0:
        raise ValueError("cap below least-squares loss")
    w, V = np.linalg.eigh(Gp)
    if w.min() <= 1e-10 * w.max():
        raise ValueError("G_P singular: diameter may be unbounded (T3 caveat)")
    Gp_mhalf = V @ np.diag(w ** -0.5) @ V.T
    lam_q = np.linalg.eigvalsh(Gp_mhalf @ Gq @ Gp_mhalf).max()
    r = np.sqrt(r2)
    return 2 * r * np.sqrt(lam_q), 2 * r
