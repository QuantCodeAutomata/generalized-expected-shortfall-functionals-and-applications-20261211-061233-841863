"""Generalized-ES functional on R^n (paper Section 2).

<<x>>_alpha^g = min_t { t + 1/(1-alpha) sum_i c_i (|x|_(i) - t)_+ }      (Definition 2.1, eq. 2.2)
              = sum_i w_i(alpha, g) |x|_(i)                              (Proposition 2.2, eqs. 2.4-2.5)

Custom implementation of the paper's formulas (no library provides this functional).

Public signatures
-----------------
get_distortion(name) -> Callable[[ndarray], ndarray]
cumulative_weights(g, n) -> ndarray (n+1,)               C_0..C_n
increment_weights(g, n) -> ndarray (n,)                  c_1..c_n
effective_weights(g, n, alpha) -> ndarray (n,)           w_1..w_n
ges_weighted(x, g, alpha) -> ndarray (...)               ordered weighted form (2.5)
ges_minimization(x, g, alpha) -> ndarray (...)           breakpoint scan of (2.2)
ges_from_weights(x, w) -> ndarray (...)                  sum_i w_i |x|_(i)
special_level_value(x, g, j) -> ndarray (...)            <<x>>_{alpha_j}^g, alpha_j = g(j/n)
interpolated_value(x, g, alpha, j) -> ndarray (...)      mu-interpolation formula
alpha_grid(g, n) -> ndarray                              alphas incl. C_i, midpoints, near 1
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from src import config

Distortion = Callable[[np.ndarray], np.ndarray]

_DISTORTIONS: dict[str, Distortion] = {
    "identity": lambda u: np.asarray(u, dtype=float),
    "square": lambda u: np.asarray(u, dtype=float) ** 2,
    "cube": lambda u: np.asarray(u, dtype=float) ** 3,
    "sqrt": lambda u: np.sqrt(np.asarray(u, dtype=float)),
    "quartic_root": lambda u: np.asarray(u, dtype=float) ** 0.25,
}


def get_distortion(name: str) -> Distortion:
    """Return the distortion function g: [0,1] -> [0,1] registered under ``name``."""
    if name not in _DISTORTIONS:
        raise KeyError(f"unknown distortion {name!r}; choose from {sorted(_DISTORTIONS)}")
    return _DISTORTIONS[name]


def cumulative_weights(g: Distortion, n: int) -> np.ndarray:
    """Cumulative weights C_0 = 0, C_i = g(i/n) for i = 0..n (Section 2.2)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    C = g(np.arange(n + 1) / n)
    C = np.asarray(C, dtype=float)
    C[0], C[-1] = 0.0, 1.0
    assert np.all(np.diff(C) >= -1e-15), "g must be non-decreasing"
    return C


def increment_weights(g: Distortion, n: int) -> np.ndarray:
    """Weights c_i = g(i/n) - g((i-1)/n), i = 1..n (Section 2.1)."""
    return np.diff(cumulative_weights(g, n))


def effective_weights(g: Distortion, n: int, alpha: float) -> np.ndarray:
    """Effective weights w_i = ((C_i - a)_+ - (C_{i-1} - a)_+) / (1 - a), eq. (2.4).

    For alpha = 1 the functional is defined as max_i |x_i| (w = e_n).
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    if alpha >= 1.0:
        w = np.zeros(n)
        w[-1] = 1.0
        return w
    C = cumulative_weights(g, n)
    plus = np.maximum(C - alpha, 0.0)
    return np.diff(plus) / (1.0 - alpha)


def _sorted_abs(x: np.ndarray) -> np.ndarray:
    """Ascending ordered absolute components along the last axis."""
    return np.sort(np.abs(np.asarray(x, dtype=float)), axis=-1)


def ges_from_weights(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """sum_i w_i |x|_(i) for precomputed effective weights; vectorised over leading axes."""
    xs = _sorted_abs(x)
    if xs.shape[-1] != w.shape[0]:
        raise ValueError("dimension mismatch between x and w")
    return xs @ w


def ges_weighted(x: np.ndarray, g: Distortion, alpha: float) -> np.ndarray:
    """Ordered weighted representation (2.5): sum_i w_i(alpha, g) |x|_(i)."""
    x = np.asarray(x, dtype=float)
    return ges_from_weights(x, effective_weights(g, x.shape[-1], alpha))


def ges_minimization(x: np.ndarray, g: Distortion, alpha: float) -> np.ndarray:
    """Minimisation form (2.2) by exact evaluation at the breakpoints.

    F(t) = t + 1/(1-alpha) sum_i c_i (|x|_(i) - t)_+ is convex piecewise linear with
    breakpoints {0} U {|x|_(i)}, so its minimum over t in R is attained at one of them.
    At alpha = 1 the value is max_i |x_i|.
    """
    x = np.asarray(x, dtype=float)
    xs = _sorted_abs(x)
    if alpha >= 1.0:
        return xs[..., -1]
    n = xs.shape[-1]
    c = increment_weights(g, n)
    t = np.concatenate([np.zeros(xs.shape[:-1] + (1,)), xs], axis=-1)  # (..., n+1)
    excess = np.maximum(xs[..., None, :] - t[..., :, None], 0.0)  # (..., n+1, n)
    F = t + (excess @ c) / (1.0 - alpha)
    return F.min(axis=-1)


def minimizer_index(g: Distortion, n: int, alpha: float) -> int:
    """Index j in {0..n-1} with C_j <= alpha < C_{j+1} (half-open convention of the proof of Prop. 2.2)."""
    C = cumulative_weights(g, n)
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must lie in [0, 1)")
    j = int(np.searchsorted(C, alpha, side="right") - 1)
    return min(j, n - 1)


def theoretical_minimizer(x: np.ndarray, g: Distortion, alpha: float) -> float:
    """t* = |x|_(j+1) for a single vector x (proof of Proposition 2.2)."""
    xs = _sorted_abs(x)
    j = minimizer_index(g, xs.shape[-1], alpha)
    return float(xs[j])


def special_level_value(x: np.ndarray, g: Distortion, j: int) -> np.ndarray:
    """<<x>>_{alpha_j}^g = 1/(1-alpha_j) sum_{i=j+1}^n c_i |x|_(i), alpha_j = g(j/n) < 1 (Section 2.2)."""
    xs = _sorted_abs(x)
    n = xs.shape[-1]
    C = cumulative_weights(g, n)
    c = np.diff(C)
    if not 0 <= j < n:
        raise ValueError("j must be in 0..n-1")
    return (xs[..., j:] @ c[j:]) / (1.0 - C[j])


def interpolated_value(x: np.ndarray, g: Distortion, alpha: float, j: int) -> np.ndarray:
    """mu <<x>>_{alpha_j} + (1-mu) <<x>>_{alpha_{j+1}} for alpha_j < alpha < alpha_{j+1} < 1 (Section 2.2)."""
    n = np.asarray(x).shape[-1]
    C = cumulative_weights(g, n)
    a_j, a_j1 = C[j], C[j + 1]
    if not (a_j < alpha < a_j1 < 1.0):
        raise ValueError("need alpha_j < alpha < alpha_{j+1} < 1")
    mu = ((a_j1 - alpha) * (1.0 - a_j)) / ((a_j1 - a_j) * (1.0 - alpha))
    return mu * special_level_value(x, g, j) + (1.0 - mu) * special_level_value(x, g, j + 1)


def alpha_grid(g: Distortion, n: int) -> np.ndarray:
    """Confidence levels: 0, every C_i (i<n), points just around C_i, midpoints between C's, a uniform grid, near 1.

    Returned values lie in [0, 1) and are sorted and unique.
    """
    C = cumulative_weights(g, n)
    inner = C[1:-1]
    pts = [0.0]
    pts += list(inner)
    pts += [a for a in inner - config.ALPHA_NEAR_C_EPS if a > 0]
    pts += [a for a in inner + config.ALPHA_NEAR_C_EPS if a < 1]
    mids = 0.5 * (C[:-1] + C[1:])
    pts += list(mids[mids < 1])
    pts += list(np.linspace(0.0, 1.0, config.ALPHA_UNIFORM_POINTS, endpoint=False))
    pts += list(config.ALPHA_NEAR_ONE)
    arr = np.unique(np.array(pts, dtype=float))
    return arr[(arr >= 0.0) & (arr < 1.0)]
