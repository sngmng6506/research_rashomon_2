"""Exact eps* for the head-only sub-class of a NAM.

Freeze every subnet's hidden units (W, C) of the reference and vary only the
output weights V and bias b. Predictions are linear in beta = (V.ravel(), b), so the
Rashomon set {beta : L(beta) <= cap} is an exact ellipsoid. Importance I_j is a
quadratic form in beta_j and the direction covariance is linear, so
  - sign flip: closed form (linear functional over an ellipsoid),
  - order flip I_k >= I_j: max of an indefinite quadratic over a ball, solved
    globally as a trust-region subproblem.
eps*(C) = smallest relative loss slack at which some head-class member violates C.
Because the head class is a subset of the NAM class, eps*_head is an UPPER bound on
the NAM eps*: a NAM search finding a counterexample at a smaller eps beats it.
"""
import numpy as np
from . import nam


class HeadClass:
    def __init__(self, p, X, y, a, ridge_rel=1e-10):
        H = nam.hidden(p, X, a)               # (n, d, h)
        n, d, h = H.shape
        self.d, self.h = d, h
        Phi = np.concatenate([H.reshape(n, d * h), np.ones((n, 1))], axis=1)
        G = Phi.T @ Phi / n
        w, U = np.linalg.eigh(G)
        keep = w > ridge_rel * w.max()
        self.T = U[:, keep] / np.sqrt(w[keep])   # beta = beta_ls + T z, loss excess = |z|^2
        self.beta_ls = np.linalg.lstsq(Phi, y, rcond=None)[0]
        self.Lmin = float(np.mean((Phi @ self.beta_ls - y) ** 2))
        self.L0 = nam.mse(p, X, y, a)
        # per-feature centered covariances
        Hc = H - H.mean(0, keepdims=True)
        Xc = X - X.mean(0)
        self.S = [Hc[:, j, :].T @ Hc[:, j, :] / n for j in range(d)]
        self.c = [Hc[:, j, :].T @ Xc[:, j] / n for j in range(d)]

    def _block(self, j, M):
        """Embed a (h,h) matrix for feature j into the full beta space."""
        D = self.d * self.h + 1
        out = np.zeros((D, D))
        out[j * self.h:(j + 1) * self.h, j * self.h:(j + 1) * self.h] = M
        return out

    def radius(self, eps):
        return np.sqrt(max(self.L0 * (1 + eps) - self.Lmin, 0.0))

    def max_quadratic(self, M, r):
        """max over |z| <= r of (b + T z)^T M (b + T z)."""
        b = self.beta_ls
        A = self.T.T @ M @ self.T
        g = self.T.T @ M @ b
        c = float(b @ M @ b)
        return c + trs_max(A, g, r)

    def order_violation(self, hi, lo, eps):
        M = self._block(lo, self.S[lo]) - self._block(hi, self.S[hi])
        return self.max_quadratic(M, self.radius(eps)) > 0

    def sign_violation(self, j, sign, eps):
        a = np.zeros(self.d * self.h + 1)
        a[j * self.h:(j + 1) * self.h] = self.c[j]
        center = float(a @ self.beta_ls)
        spread = self.radius(eps) * np.linalg.norm(self.T.T @ a)
        # violation if the linear functional can reach the opposite sign
        return (center - spread < 0) if sign > 0 else (center + spread > 0)

    def decision_violation(self, phi, tau, sign, eps):
        """phi: head features at the operating point (length d*h+1); prediction = phi @ beta."""
        center = float(phi @ self.beta_ls) - tau
        spread = self.radius(eps) * np.linalg.norm(self.T.T @ phi)
        return (center - spread < 0) if sign > 0 else (center + spread > 0)

    def eps_star(self, concl, eps_max, tol=1e-4):
        """Smallest eps in [0, eps_max] with a violating member; inf if none."""
        def viol(e):
            if concl["type"] == "order":
                return self.order_violation(concl["hi"], concl["lo"], e)
            if concl["type"] == "sign":
                return self.sign_violation(concl["j"], concl["sign"], e)
            if concl["type"] == "dec":
                return self.decision_violation(concl["phi"], concl["tau"], concl["sign"], e)
            j = concl["j"]
            return any(self.order_violation(j, k, e) for k in range(self.d) if k != j)
        if not viol(eps_max):
            return float("inf")
        lo, hi = -1.0, eps_max          # eps may be negative if beta_ls already violates
        lo = max(lo, self.Lmin / self.L0 - 1)
        if viol(lo):
            return lo
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if viol(mid):
                hi = mid
            else:
                lo = mid
        return hi


def trs_max(A, g, r):
    """max_{|z|<=r} z^T A z + 2 g^T z, global (A symmetric, possibly indefinite).
    Equivalent to -min z^T P z + 2 q^T z with P=-A, q=-g."""
    if r <= 0:
        return 0.0
    P, q = -A, -g
    d, Q = np.linalg.eigh(P)
    qt = Q.T @ q
    obj = lambda z: float(z @ P @ z + 2 * q @ z)
    # interior solution if P positive definite and minimizer inside the ball
    if d.min() > 1e-14:
        z = -Q @ (qt / d)
        if np.linalg.norm(z) <= r:
            return -obj(z)
    lam_lo = max(0.0, -d.min())
    norm = lambda lam: np.sqrt(np.sum((qt / (d + lam)) ** 2))
    small = np.abs(d + lam_lo) < 1e-12 * max(1.0, abs(d).max())
    if small.any() and np.all(np.abs(qt[small]) < 1e-12 * (np.abs(qt).max() + 1e-300)):
        # hard case: solution at lam_lo plus a component along the min eigenvector
        zt = np.zeros_like(qt)
        nz = ~small
        zt[nz] = -qt[nz] / (d[nz] + lam_lo)
        rest = r ** 2 - np.sum(zt ** 2)
        if rest >= 0:
            zt[np.argmax(small)] = np.sqrt(rest)
            return -obj(Q @ zt)
    lo = lam_lo + 1e-15
    hi = lam_lo + max(1.0, np.linalg.norm(qt) / r) * 2
    while norm(hi) > r:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if norm(mid) > r:
            lo = mid
        else:
            hi = mid
    z = -Q @ (qt / (d + hi))
    return -obj(z)
