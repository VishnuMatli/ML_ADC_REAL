"""Improved Fuzzy C-Means (paper section 2.5).

Gaussian kernel replaces Euclidean distance (Eq. 13) and a monotonic
logarithmic constraint keeps cluster members in sequential time order (Eq. 15).
Also provides ordered degradation-stage boundaries via a change-point search.
"""
from __future__ import annotations

import numpy as np


def gaussian_kernel(Y: np.ndarray, U: np.ndarray, eps: float) -> np.ndarray:
    """K(y_t, u_i) = exp(-|y_t-u_i|^2/eps^2) normalized over clusters (Eq. 13).

    Y: (N,) features; U: (C,) centres. Returns (C, N).
    """
    d2 = (Y[None, :] - U[:, None]) ** 2          # (C, N)
    K = np.exp(-d2 / (eps ** 2 + 1e-12))
    K = K / (K.sum(axis=0, keepdims=True) + 1e-12)
    return K


def kernel_fcm(Y: np.ndarray, C: int = 3, m: float = 2.0, eps: float = 0.3,
               lam: float = 1e-4, iters: int = 200, tol: float = 1e-5,
               seed: int = 0):
    """Improved kernel FCM (Eqs. 13-15). Returns membership W (C, N), centres U."""
    rng = np.random.default_rng(seed)
    N = Y.shape[0]
    # initialise centres from quantiles
    U = np.quantile(Y, np.linspace(0.1, 0.9, C)).astype(np.float64)
    W = rng.random((C, N)) + 1e-6
    W /= W.sum(axis=0, keepdims=True)
    hist = []
    for it in range(iters):
        K = gaussian_kernel(Y, U, eps)                     # (C, N)
        d = 1.0 - K + 1e-9                                 # kernel "distance"
        # membership update with monotonic log constraint (Eq. 15)
        Wm = W ** m
        n_c = Wm.sum(axis=1)                               # (C,) total membership per cluster
        cost = d + lam * (np.log(n_c + 1e-12) + 1.0)[:, None]
        W = cost ** (-1.0 / (m - 1.0))
        W = np.maximum(W, 1e-12)
        W /= W.sum(axis=0, keepdims=True)
        # centre update (kernel-weighted)
        Wm = W ** m
        num = (Wm * K * Y[None, :]).sum(axis=1)
        den = (Wm * K).sum(axis=1) + 1e-12
        U_new = num / den
        J = float((Wm * d).sum() + lam * np.sum(Wm * np.log(Wm + 1e-12)))
        hist.append(J)
        shift = float(np.abs(U_new - U).max())
        U = U_new
        if shift < tol:
            break
    hard = W.argmax(axis=0)
    return W, U, hard, hist


def ordered_stages(Y: np.ndarray, min_healthy: int = 10, min_len: int = 5):
    """Exact 2-boundary change-point search -> healthy / initial / rapid.

    Cost = n * log(variance) per segment so a quiet healthy stage is separated
    from the more volatile degradation stages. Returns (t1, t2).
    """
    N = len(Y)
    s = np.r_[0, np.cumsum(Y)]
    q = np.r_[0, np.cumsum(Y ** 2)]

    def sse(a, b):
        n = b - a
        if n < 2:
            return 0.0
        var = (q[b] - q[a] - (s[b] - s[a]) ** 2 / n) / n
        return n * np.log(max(var, 1e-8) + 1e-5)

    best = (np.inf, None, None)
    for t1 in range(min_healthy, N - 2 * min_len + 1):
        t2s = np.arange(t1 + min_len, N - min_len + 1)
        costs = np.array([sse(0, t1) + sse(t1, int(t2)) + sse(int(t2), N)
                          for t2 in t2s])
        k = int(costs.argmin())
        if costs[k] < best[0]:
            best = (costs[k], t1, int(t2s[k]))
    _, t1, t2 = best
    return t1, t2
