"""Exp 1: generalized-ES functional, ordered weighted representation (Def. 2.1, Prop. 2.2, Example 2.1, Prop. 2.3).

Run: python -m exp.exp1
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

from data.generate_synthetic import adversarial_vectors, random_vectors
from src import config
from src.ges import (alpha_grid, cumulative_weights, effective_weights, ges_minimization, ges_weighted,
                     get_distortion, increment_weights, interpolated_value, minimizer_index,
                     special_level_value, theoretical_minimizer)
from src.report import save_table


def _vectors(n: int, rng: np.random.Generator) -> np.ndarray:
    parts = [random_vectors(n, config.EXP1_N_VECTORS, d, rng) for d in config.EXP1_DISTRIBUTIONS]
    return np.concatenate(parts + [adversarial_vectors(n, rng)])


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))


def example_2_1() -> pd.DataFrame:
    """Example 2.1: x=(0,2), y=(1,1), n=2, alpha=0."""
    rows = []
    for name, expect_x, expect_y in [("identity", 1.0, 1.0), ("square", 1.5, 1.0)]:
        g = get_distortion(name)
        vx = float(ges_weighted(np.array([0.0, 2.0]), g, 0.0))
        vy = float(ges_weighted(np.array([1.0, 1.0]), g, 0.0))
        mx = float(ges_minimization(np.array([0.0, 2.0]), g, 0.0))
        my = float(ges_minimization(np.array([1.0, 1.0]), g, 0.0))
        rows.append({"g": name, "value_x": vx, "paper_x": expect_x, "value_y": vy, "paper_y": expect_y,
                     "min_form_x": mx, "min_form_y": my,
                     "match": bool(np.allclose([vx, vy, mx, my], [expect_x, expect_y] * 2, atol=1e-12))})
    return pd.DataFrame(rows)


def run_core_checks(rng: np.random.Generator) -> pd.DataFrame:
    """Per (g, n): agreement, weights, endpoints, monotonicity, minimizer, special levels, interpolation."""
    rows = []
    fine = np.concatenate([np.linspace(0.0, 1.0, config.EXP1_ALPHA_FINE_POINTS)])
    for gname in config.DISTORTION_NAMES:
        g = get_distortion(gname)
        for n in config.DIM_LIST:
            X = _vectors(n, rng)
            grid = alpha_grid(g, n)
            C = cumulative_weights(g, n)
            c = increment_weights(g, n)
            max_agree, max_wsum, min_w = 0.0, 0.0, np.inf
            max_tstar = 0.0
            for a in grid:
                w = effective_weights(g, n, float(a))
                min_w = min(min_w, float(w.min()))
                max_wsum = max(max_wsum, abs(float(w.sum()) - 1.0))
                vw, vm = ges_weighted(X, g, float(a)), ges_minimization(X, g, float(a))
                max_agree = max(max_agree, _rel(vm, vw))
                # minimizer t* = |x|_(j+1) attains the minimum of F(t)
                j = minimizer_index(g, n, float(a))
                xs = np.sort(np.abs(X), axis=1)
                t = xs[:, j]
                F = t + (np.maximum(xs - t[:, None], 0.0) @ c) / (1.0 - a)
                max_tstar = max(max_tstar, _rel(F, vw))
            # monotonicity in alpha
            vals = np.stack([ges_weighted(X, g, float(a)) for a in fine[:-1]] + [np.max(np.abs(X), axis=1)])
            mono_min_step = float(np.min(np.diff(vals, axis=0)))
            xs = np.sort(np.abs(X), axis=1)
            alpha0_err = _rel(ges_weighted(X, g, 0.0), xs @ c)
            alpha1_err = _rel(ges_minimization(X, g, 1.0), xs[:, -1])
            # special levels and interpolation
            sp_err, ip_err = 0.0, 0.0
            for j in range(n):
                aj = C[j]
                if aj < 1.0:
                    sp_err = max(sp_err, _rel(ges_weighted(X, g, float(aj)), special_level_value(X, g, j)))
                if j + 1 < n and C[j] < C[j + 1] < 1.0:
                    for frac in (0.1, 0.5, 0.9):
                        a = C[j] + frac * (C[j + 1] - C[j])
                        ip_err = max(ip_err, _rel(ges_weighted(X, g, float(a)), interpolated_value(X, g, float(a), j)))
            rows.append({"g": gname, "n": n, "n_vectors": len(X), "n_alphas": len(grid),
                         "max_rel_diff_min_vs_weighted": max_agree, "min_weight": min_w,
                         "max_weight_sum_error": max_wsum, "max_rel_diff_minimizer": max_tstar,
                         "min_alpha_increment": mono_min_step, "alpha0_error": alpha0_err,
                         "alpha1_error": alpha1_err, "special_level_error": sp_err,
                         "interpolation_error": ip_err})
    return pd.DataFrame(rows)


def run_comparison(rng: np.random.Generator) -> pd.DataFrame:
    """Prop. 2.3 / Cor. 2.4: <<.>>^{u^2} >= <<.>>^{u} >= <<.>>^{sqrt(u)}; also cube >= square, identity >= quartic root."""
    chain = [("square", "identity"), ("identity", "sqrt"), ("cube", "square"), ("sqrt", "quartic_root")]
    rows = []
    for n in config.DIM_LIST:
        X = _vectors(n, rng)
        alphas = np.unique(np.concatenate([alpha_grid(get_distortion(a), n) for a, _ in chain]))
        for ga, gb in chain:  # g_a <= g_b pointwise  =>  <<x>>^{g_a} >= <<x>>^{g_b}
            worst = np.inf
            for a in alphas:
                d = ges_weighted(X, get_distortion(ga), float(a)) - ges_weighted(X, get_distortion(gb), float(a))
                worst = min(worst, float(np.min(d)))
            rows.append({"n": n, "g_small": ga, "g_large": gb, "min_difference": worst, "holds": worst >= -1e-12})
        for gname in config.CONVEX_DISTORTIONS:  # Corollary 2.4
            worst = min(float(np.min(ges_weighted(X, get_distortion(gname), float(a))
                                     - ges_weighted(X, get_distortion("identity"), float(a)))) for a in alphas)
            rows.append({"n": n, "g_small": gname, "g_large": "identity(Cor 2.4)", "min_difference": worst,
                         "holds": worst >= -1e-12})
    return pd.DataFrame(rows)


def run_es_crosscheck(rng: np.random.Generator) -> pd.DataFrame:
    """Identity distortion: <<x>> = ES_alpha(|X|), X uniform on the components, via the Rockafellar-Uryasev LP (cvxpy)."""
    g = get_distortion("identity")
    rows = []
    for n in config.EXP1_CROSSCHECK_N:
        worst = 0.0
        for x in random_vectors(n, config.EXP1_CROSSCHECK_VECTORS, "student_t", rng):
            for a in (0.0, 0.3, 0.7, 0.95):
                t, u = cp.Variable(), cp.Variable(n, nonneg=True)
                prob = cp.Problem(cp.Minimize(t + cp.sum(u) / (n * (1.0 - a))), [u >= np.abs(x) - t])
                prob.solve(solver=cp.CLARABEL)
                worst = max(worst, abs(prob.value - float(ges_weighted(x, g, a))) / max(1.0, abs(prob.value)))
        rows.append({"n": n, "max_rel_diff_vs_Rockafellar_Uryasev": worst})
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(config.SEED)
    ex = example_2_1()
    core = run_core_checks(rng)
    comp = run_comparison(rng)
    es = run_es_crosscheck(rng)
    save_table(ex, "exp1_example_2_1")
    save_table(core, "exp1_core_checks")
    save_table(comp, "exp1_comparison")
    save_table(es, "exp1_es_crosscheck")
    print(ex.to_string(index=False))
    print(core.describe().T[["min", "max"]].to_string())
    print("comparison all hold:", bool(comp["holds"].all()))
    print(es.to_string(index=False))


if __name__ == "__main__":
    main()
