"""Exp 3: dual norm of the generalized-ES norm (Lemma 3.4, Proposition 3.5, Corollary 3.6, Proposition 3.7).

Run: python -m exp.exp3 [--full]    (--full uses config.EXP3_N_Y_LP_FULL LPs per configuration)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from data.generate_synthetic import adversarial_vectors, mixed_vectors, sparse_vectors
from src import config
from src.dual import (dual_closed_form, dual_lp, dual_owl, dual_standard_es, halfspace_matrix)
from src.ges import alpha_grid, cumulative_weights, effective_weights, ges_from_weights, get_distortion
from src.norm_checks import weights_sorted
from src.report import save_table


def _y_sample(n: int, count: int, rng: np.random.Generator) -> np.ndarray:
    k = count // 4
    return np.concatenate([mixed_vectors(n, count - k, rng), sparse_vectors(n, k, rng), adversarial_vectors(n, rng)])


def norm_alphas(gname: str, n: int) -> list[float]:
    """Alpha levels of the grid at which the effective weights are non-decreasing (condition (3.1))."""
    g = get_distortion(gname)
    return [float(a) for a in alpha_grid(g, n) if weights_sorted(effective_weights(g, n, float(a)))]


def run_small_dims(n_lp: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for gname in config.DISTORTION_NAMES:
        g = get_distortion(gname)
        for n in config.EXP3_DIMS:
            C = cumulative_weights(g, n)
            for a in norm_alphas(gname, n) + [1.0]:
                w = effective_weights(g, n, a)
                A = halfspace_matrix(w)
                Y = _y_sample(n, config.EXP3_N_Y_CLOSED, rng)
                Dc, Do = dual_closed_form(Y, g, a), dual_owl(Y, g, a)
                owl_err = float(np.max(np.abs(Dc - Do)))
                lp_err, tight_err, primal_err, hoeld_viol = 0.0, 0.0, 0.0, 0
                for y in Y[:n_lp]:
                    val, xs = dual_lp(y, A)
                    d = float(dual_closed_form(y, g, a))
                    lp_err = max(lp_err, abs(d - val) / max(1.0, d))
                    if np.any(y != 0):
                        nx = float(ges_from_weights(xs, w))
                        primal_err = max(primal_err, abs(nx - 1.0))
                        tight_err = max(tight_err, abs(float(y @ xs) - d * nx) / max(1.0, d))
                X = mixed_vectors(n, 2000, rng)
                Yh = mixed_vectors(n, 2000, rng)
                lhs = np.sum(X * Yh, axis=1)
                rhs = dual_closed_form(Yh, g, a) * ges_from_weights(X, w)
                hoeld_viol = int(np.sum(lhs > rhs + 1e-9 * np.maximum(1.0, rhs)))
                rows.append({"g": gname, "n": n, "alpha": a, "n_y_closed": len(Y), "n_y_lp": min(n_lp, len(Y)),
                             "n_halfspaces": len(A), "max_abs_closed_vs_owl": owl_err,
                             "max_rel_closed_vs_lp": lp_err, "max_abs_primal_norm_of_lp_optimiser_minus_1": primal_err,
                             "max_rel_holder_tightness_gap": tight_err, "holder_violations": hoeld_viol,
                             "alpha_ge_C_nm1": bool(a >= C[n - 1]),
                             "dual_equals_l1_when_alpha_ge_C_nm1": (
                                 bool(np.allclose(Dc, np.abs(Y).sum(axis=1), rtol=1e-12, atol=1e-12))
                                 if a >= C[n - 1] else None)})
    return pd.DataFrame(rows)


def run_standard_es(rng: np.random.Generator) -> pd.DataFrame:
    """Corollary 3.6 for g(u)=u, all dimensions in EXP3_DIMS and EXP3_LARGE_DIMS."""
    g = get_distortion("identity")
    rows = []
    for n in config.EXP3_DIMS + config.EXP3_LARGE_DIMS:
        Y = _y_sample(n, config.EXP3_N_Y_CLOSED, rng)
        worst = 0.0
        for a in alpha_grid(g, n):
            worst = max(worst, float(np.max(np.abs(dual_closed_form(Y, g, float(a)) - dual_standard_es(Y, float(a))))))
        rows.append({"n": n, "n_alphas": len(alpha_grid(g, n)), "max_abs_diff_vs_corollary_3_6": worst})
    return pd.DataFrame(rows)


def run_large_dims(rng: np.random.Generator) -> pd.DataFrame:
    """Closed form versus OWL dual for n in EXP3_LARGE_DIMS (no LP enumeration)."""
    rows = []
    for gname in config.DISTORTION_NAMES:
        g = get_distortion(gname)
        for n in config.EXP3_LARGE_DIMS:
            Y = _y_sample(n, config.EXP3_N_Y_CLOSED, rng)
            alphas = norm_alphas(gname, n)
            worst = max(float(np.max(np.abs(dual_closed_form(Y, g, a) - dual_owl(Y, g, a)))) for a in alphas)
            rows.append({"g": gname, "n": n, "n_norm_alphas": len(alphas), "max_abs_closed_vs_owl": worst})
    return pd.DataFrame(rows)


def main(full: bool = False) -> None:
    rng = np.random.default_rng(config.SEED + 3)
    n_lp = config.EXP3_N_Y_LP_FULL if full else config.EXP3_N_Y_LP
    small, es, large = run_small_dims(n_lp, rng), run_standard_es(rng), run_large_dims(rng)
    save_table(small, "exp3_small_dims")
    save_table(es, "exp3_standard_es")
    save_table(large, "exp3_large_dims")
    print("configs:", len(small), " max closed-vs-OWL:", small.max_abs_closed_vs_owl.max(),
          " max closed-vs-LP:", small.max_rel_closed_vs_lp.max())
    print("Holder violations:", int(small.holder_violations.sum()),
          " max tightness gap:", small.max_rel_holder_tightness_gap.max())
    print(es.to_string(index=False))
    print(large.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    main(parser.parse_args().full)
