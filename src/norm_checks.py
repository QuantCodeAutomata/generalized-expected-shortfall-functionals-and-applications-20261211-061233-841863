"""Numerical tests of the norm characterisation (Theorem 3.1, Corollaries 3.2-3.3).

Public signatures
-----------------
weights_sorted(w, tol) -> bool                       condition (3.1): w_1 <= ... <= w_n
violation_ratio(x, y, w) -> ndarray                  (<<x+y>> - <<x>> - <<y>>) / max(1, <<x+y>>)
necessity_violations(n, w, tol) -> list[int]         k in 1..n-1 whose necessity pair violates midpoint convexity
predicted_necessity_ks(w, tol) -> list[int]          k with w_{n-k} > w_{n-k+1}
check_configuration(g, n, alpha, rng) -> dict        all axiom tests for one (g, n, alpha)
linf_reduction_check(g, n, alpha, x) -> dict         Corollary 3.3 tests
constant_vector_error(g, n, alpha, c) -> float       | <<c*1>> - |c| |
phase_transition_scan(alphas, n_pairs, rng) -> DataFrame  n=2, g=sqrt(u) scan
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.generate_synthetic import mixed_vectors, necessity_pair, sparse_vectors
from src import config
from src.ges import cumulative_weights, effective_weights, ges_from_weights, get_distortion


def weights_sorted(w: np.ndarray, tol: float = config.EXP2_WEIGHT_ORDER_TOL) -> bool:
    """Condition (3.1): effective weights non-decreasing (up to ``tol``)."""
    return bool(np.all(np.diff(w) >= -tol))


def violation_ratio(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Triangle-inequality excess (<<x+y>> - <<x>> - <<y>>) / max(1, <<x+y>>) row-wise."""
    fx, fy, fxy = ges_from_weights(x, w), ges_from_weights(y, w), ges_from_weights(x + y, w)
    return (fxy - fx - fy) / np.maximum(1.0, fxy)


def predicted_necessity_ks(w: np.ndarray, tol: float = config.EXP2_WEIGHT_ORDER_TOL) -> list[int]:
    """k in 1..n-1 with w_{n-k} > w_{n-k+1} (1-based), i.e. w[n-k-1] > w[n-k]."""
    n = len(w)
    return [k for k in range(1, n) if w[n - k - 1] - w[n - k] > tol]


def necessity_violations(n: int, w: np.ndarray, tol: float = config.EXP2_VIOLATION_TOL) -> list[int]:
    """k whose necessity pair (proof of Theorem 3.1) breaks midpoint convexity of <<.>>."""
    bad = []
    for k in range(1, n):
        x, y = necessity_pair(n, k)
        lhs = ges_from_weights((x + y) / 2.0, w)
        rhs = 0.5 * (ges_from_weights(x, w) + ges_from_weights(y, w))
        if lhs - rhs > tol:
            bad.append(k)
    return bad


def _random_pairs(n: int, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Pairs from a mixture of dense random vectors and sparse/tied vectors."""
    n_sparse = count // 3
    x = np.concatenate([mixed_vectors(n, count - n_sparse, rng), sparse_vectors(n, n_sparse, rng)])
    y = np.concatenate([mixed_vectors(n, count - n_sparse, rng), sparse_vectors(n, n_sparse, rng)])
    return x, y


def check_configuration(g_name: str, n: int, alpha: float, rng: np.random.Generator,
                        n_vectors: int = config.EXP2_N_VECTORS,
                        n_pairs: int = config.EXP2_N_PAIRS) -> dict:
    """Run every norm-axiom test for one configuration and compare with the Theorem 3.1 prediction.

    Returns a dict with the predicted status (sorted weights), the empirical status (all
    tests passed), maximal violation ratios and counts.
    """
    g = get_distortion(g_name)
    w = effective_weights(g, n, alpha)
    predicted = weights_sorted(w)

    x = mixed_vectors(n, n_vectors, rng)
    fx = ges_from_weights(x, w)
    pos_def_ok = bool(np.all(fx[np.any(x != 0, axis=1)] > 0) and ges_from_weights(np.zeros(n), w) == 0.0)
    homog_err = 0.0
    for lam in config.EXP2_HOMOGENEITY_LAMBDAS:
        homog_err = max(homog_err, float(np.max(np.abs(ges_from_weights(lam * x, w) - abs(lam) * fx)
                                                / np.maximum(1.0, np.abs(lam) * fx))))

    tri_viol, mid_viol, tri_max, mid_max = 0, 0, -np.inf, -np.inf
    done = 0
    while done < n_pairs:
        m = min(config.EXP2_PAIR_CHUNK, n_pairs - done)
        xa, ya = _random_pairs(n, m, rng)
        r = violation_ratio(xa, ya, w)
        tri_viol += int(np.sum(r > config.EXP2_VIOLATION_TOL))
        tri_max = max(tri_max, float(r.max()))
        fm = ges_from_weights((xa + ya) / 2.0, w)
        mid = (fm - 0.5 * (ges_from_weights(xa, w) + ges_from_weights(ya, w))) / np.maximum(1.0, fm)
        mid_viol += int(np.sum(mid > config.EXP2_VIOLATION_TOL))
        mid_max = max(mid_max, float(mid.max()))
        done += m

    found_ks = necessity_violations(n, w)
    directed_viol = len(found_ks)
    empirical = (pos_def_ok and homog_err < 1e-12 and tri_viol == 0 and mid_viol == 0 and directed_viol == 0)
    return {
        "g": g_name, "n": n, "alpha": alpha,
        "predicted_norm": predicted, "empirical_norm": bool(empirical),
        "mismatch": predicted != bool(empirical),
        "pos_def_ok": pos_def_ok, "homogeneity_max_err": homog_err,
        "triangle_violations": tri_viol, "triangle_max_ratio": tri_max,
        "midpoint_violations": mid_viol, "midpoint_max_ratio": mid_max,
        "necessity_ks_found": len(found_ks),
        "necessity_ks_predicted": len(predicted_necessity_ks(w)),
        "necessity_match": found_ks == predicted_necessity_ks(w),
    }


def linf_reduction_check(g_name: str, n: int, alpha: float, x: np.ndarray) -> dict:
    """Corollary 3.3: <<x>> = max|x_i| iff alpha >= C_{n-1}; strictly smaller below C_{n-1} (distinct top magnitudes)."""
    g = get_distortion(g_name)
    C = cumulative_weights(g, n)
    w = effective_weights(g, n, alpha)
    val = ges_from_weights(x, w)
    xs = np.sort(np.abs(x), axis=-1)
    mx = xs[..., -1]
    equal = np.abs(val - mx) <= 1e-12 * np.maximum(1.0, mx)
    distinct = xs[..., -2] < xs[..., -1] - 1e-12 if n >= 2 else np.zeros_like(mx, dtype=bool)
    if alpha >= C[n - 1]:
        ok = bool(np.all(equal))
    else:
        ok = bool(np.all(val[distinct] < mx[distinct] - 1e-15))
    return {"alpha_ge_C_nm1": bool(alpha >= C[n - 1]), "ok": ok}


def constant_vector_error(g_name: str, n: int, alpha: float, c: float) -> float:
    """| <<c * 1_n>>_alpha^g - |c| | (the functional is not translation invariant)."""
    w = effective_weights(get_distortion(g_name), n, alpha)
    return float(abs(ges_from_weights(np.full(n, c), w) - abs(c)))


def phase_transition_scan(alphas: np.ndarray, n_pairs: int, rng: np.random.Generator) -> pd.DataFrame:
    """n = 2, g = sqrt(u): weight ordering and triangle violations over an alpha grid.

    The directed seed x=(1,0), y=(0,1) is always included in the pair sample.
    """
    g = get_distortion("sqrt")
    rows = []
    for a in alphas:
        w = effective_weights(g, 2, float(a))
        x, y = _random_pairs(2, n_pairs, rng)
        x = np.vstack([x, [1.0, 0.0]])
        y = np.vstack([y, [0.0, 1.0]])
        r = violation_ratio(x, y, w)
        rows.append({"alpha": float(a), "w1": w[0], "w2": w[1], "weights_sorted": weights_sorted(w),
                     "violations": int(np.sum(r > config.EXP2_VIOLATION_TOL)), "max_ratio": float(r.max())})
    return pd.DataFrame(rows)
