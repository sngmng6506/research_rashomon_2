"""Behaviour descriptors, coverage (greedy delta-packing) and diameter."""
import numpy as np
from . import mlp


def t_pred(p, Xq, activation, s):
    """Predictions on a Q sample, divided by the label scale s."""
    return mlp.forward(p, Xq, activation) / s


def t_rel(p, Xp, activation):
    """Feature reliance on P: mean squared input gradient per (standardized) feature,
    normalized to sum 1. Q-free."""
    g = mlp.input_grad(p, Xp, activation)
    r = np.mean(g * g, axis=0)
    tot = r.sum()
    return r / tot if tot > 0 else np.full(len(r), 1.0 / len(r))


def pdist_rms(V):
    """Pairwise RMS distance between rows of V (n_models, n_points)."""
    sq = np.sum(V * V, axis=1)
    D2 = (sq[:, None] + sq[None, :] - 2 * V @ V.T) / V.shape[1]
    return np.sqrt(np.maximum(D2, 0.0))


def pdist_l1(V):
    return np.abs(V[:, None, :] - V[None, :, :]).sum(-1)


def packing(Dm, delta, start=0):
    """Greedy farthest-point delta-packing starting from index `start` (the reference
    model). Returns the number of selected members, all pairwise >= delta apart."""
    n = len(Dm)
    if n == 0:
        return 0
    sel = [start]
    mind = Dm[start].copy()
    while True:
        j = int(np.argmax(mind))
        if mind[j] < delta:
            break
        sel.append(j)
        mind = np.minimum(mind, Dm[j])
    return len(sel)


def diameter(Dm):
    return float(Dm.max()) if len(Dm) else 0.0
