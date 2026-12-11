"""Dual norm of the generalized-ES norm (paper Section 3.2).

Public signatures
-----------------
tail_sums(y) -> ndarray (..., n)                         entry i-1 = sum_{k=i}^n |y|_(k)
dual_closed_form(y, g, alpha) -> ndarray (...)           Proposition 3.5, eq. (3.4)
dual_owl(y, g, alpha) -> ndarray (...)                   Lemma 3.4, max_i tail_i / sum_{k>=i} w_k
halfspace_matrix(w) -> ndarray (m, n)                    unique rows v_{pi,s} of Proposition 3.7
dual_lp(y, A) -> (float, ndarray)                        sup{ y'x : A x <= 1 } and the optimiser
dual_standard_es(y, alpha) -> ndarray (...)              Corollary 3.6, max{||y||_1, n(1-alpha)||y||_inf}
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linprog

from src.ges import Distortion, cumulative_weights, effective_weights, minimizer_index


def tail_sums(y: np.ndarray) -> np.ndarray:
    """Sums of the n-i+1 largest absolute components, i = 1..n (entry i-1)."""
    ys = np.sort(np.abs(np.asarray(y, dtype=float)), axis=-1)
    return np.flip(np.cumsum(np.flip(ys, axis=-1), axis=-1), axis=-1)


def dual_closed_form(y: np.ndarray, g: Distortion, alpha: float) -> np.ndarray:
    """Closed-form dual (3.4): max{ ||y||_1, max_{j+2<=i<=n} (1-alpha)/(1-C_{i-1}) sum_{k=i}^n |y|_(k) }.

    j is the index with C_j <= alpha < C_{j+1}; for alpha >= C_{n-1} the dual is ||y||_1.
    """
    y = np.asarray(y, dtype=float)
    n = y.shape[-1]
    T = tail_sums(y)
    out = T[..., 0]
    if alpha >= 1.0:
        return out
    C = cumulative_weights(g, n)
    j = minimizer_index(g, n, alpha)
    for i in range(j + 2, n + 1):
        out = np.maximum(out, (1.0 - alpha) / (1.0 - C[i - 1]) * T[..., i - 1])
    return out


def dual_owl(y: np.ndarray, g: Distortion, alpha: float) -> np.ndarray:
    """Lemma 3.4: Omega_w^*(y) = max_i sum_{k>=i}|y|_(k) / sum_{k>=i} w_k (w sorted non-decreasing)."""
    y = np.asarray(y, dtype=float)
    n = y.shape[-1]
    w = effective_weights(g, n, alpha)
    if np.any(np.diff(w) < -1e-12):
        raise ValueError("Lemma 3.4 requires non-decreasing weights")
    denom = np.flip(np.cumsum(np.flip(w)))
    return np.max(tail_sums(y) / denom, axis=-1)


def halfspace_matrix(w: np.ndarray) -> np.ndarray:
    """Unique rows v_{pi,s} = (s_1 w_pi(1), ..., s_n w_pi(n)) over all permutations and signs (Proposition 3.7)."""
    n = len(w)
    perms = np.array(list(itertools.permutations(range(n))))
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    wp = np.asarray(w, dtype=float)[perms]  # (n!, n)
    rows = (wp[:, None, :] * signs[None, :, :]).reshape(-1, n)
    return np.unique(np.round(rows, 15), axis=0)


def dual_lp(y: np.ndarray, A: np.ndarray) -> tuple[float, np.ndarray]:
    """sup{ y'x : A x <= 1 } by linear programming (HiGHS); returns the value and the optimiser."""
    n = A.shape[1]
    res = linprog(c=-np.asarray(y, dtype=float), A_ub=A, b_ub=np.ones(A.shape[0]),
                  bounds=[(None, None)] * n, method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    return float(-res.fun), res.x


def dual_standard_es(y: np.ndarray, alpha: float) -> np.ndarray:
    """Corollary 3.6 (g(u)=u): max{ ||y||_1, n (1-alpha) ||y||_inf }."""
    y = np.asarray(y, dtype=float)
    n = y.shape[-1]
    return np.maximum(np.abs(y).sum(axis=-1), n * (1.0 - alpha) * np.abs(y).max(axis=-1))
