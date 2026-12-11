"""Exp 2: norm characterization (Theorem 3.1) and Corollaries 3.2, 3.3.

Run: python -m exp.exp2
The protocol uses 1e4 vectors and 1e5 pairs per configuration (config.EXP2_*); --full selects the paper values.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from data.generate_synthetic import mixed_vectors
from src import config
from src.ges import alpha_grid, cumulative_weights, effective_weights, get_distortion, ges_from_weights
from src.norm_checks import (check_configuration, constant_vector_error, linf_reduction_check,
                             phase_transition_scan, violation_ratio)
from src.report import save_table


def counterexample_2d() -> pd.DataFrame:
    """g = sqrt, alpha = 0, n = 2, x=(1,0), y=(0,1): <<x+y>> = 1 > 2(1 - 1/sqrt 2) = <<x>> + <<y>>."""
    w = effective_weights(get_distortion("sqrt"), 2, 0.0)
    x, y = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    lhs, fx, fy = (float(ges_from_weights(v, w)) for v in (x + y, x, y))
    return pd.DataFrame([{"w1": w[0], "w2": w[1], "norm_x_plus_y": lhs, "norm_x": fx, "norm_y": fy,
                          "sum_of_norms": fx + fy, "paper_sum_of_norms": 2 * (1 - 1 / np.sqrt(2)),
                          "triangle_violated": lhs > fx + fy + 1e-12}])


def run_configurations(n_vectors: int, n_pairs: int) -> pd.DataFrame:
    rng = np.random.default_rng(config.SEED + 2)
    rows = []
    for gname in config.DISTORTION_NAMES:
        g = get_distortion(gname)
        for n in config.DIM_LIST:
            t0 = time.time()
            for a in alpha_grid(g, n):
                rows.append(check_configuration(gname, n, float(a), rng, n_vectors, n_pairs))
            print(f"  {gname} n={n}: {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def run_linf_and_constants(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for gname in config.DISTORTION_NAMES:
        g = get_distortion(gname)
        for n in config.DIM_LIST:
            C = cumulative_weights(g, n)
            x = mixed_vectors(n, 500, rng)
            alphas = [float(C[n - 1]), float(min(C[n - 1] + 1e-3, 0.9999)), float(0.5 * (C[n - 1] + 1.0)),
                      float(C[n - 1] - 1e-6) if C[n - 1] > 1e-6 else 0.0]
            for a in alphas:
                if a < 0.0 or a >= 1.0:
                    continue
                res = linf_reduction_check(gname, n, a, x)
                const_err = max(constant_vector_error(gname, n, a, c) for c in config.EXP2_CONSTANT_C)
                rows.append({"g": gname, "n": n, "alpha": a, **res, "max_constant_vector_error": const_err})
    return pd.DataFrame(rows)


def summarise(cfg: pd.DataFrame) -> pd.DataFrame:
    """Per (g, n): configuration counts and predicted-vs-empirical status mismatches."""
    out = cfg.groupby(["g", "n"]).agg(
        n_configs=("alpha", "size"), n_predicted_norm=("predicted_norm", "sum"),
        n_empirical_norm=("empirical_norm", "sum"), mismatches=("mismatch", "sum"),
        necessity_mismatches=("necessity_match", lambda s: int((~s).sum())),
        max_homogeneity_err=("homogeneity_max_err", "max"),
        pos_def_failures=("pos_def_ok", lambda s: int((~s).sum())),
        max_triangle_ratio_in_norm_configs=("triangle_max_ratio", "max")).reset_index()
    return out


def main(full: bool = False) -> None:
    n_vectors = config.EXP2_N_VECTORS
    n_pairs = config.EXP2_N_PAIRS if full else config.EXP2_N_PAIRS_RUN
    rng = np.random.default_rng(config.SEED + 20)
    ce = counterexample_2d()
    print(ce.to_string(index=False))
    cfg = run_configurations(n_vectors, n_pairs)
    summ = summarise(cfg)
    phase = phase_transition_scan(np.linspace(0.0, 0.999, config.EXP2_PHASE_ALPHA_POINTS), config.EXP2_PHASE_PAIRS, rng)
    thr = np.sqrt(2) - 1
    below, above = phase[phase.alpha < thr - 1e-9], phase[phase.alpha >= thr - 1e-12]
    phase_summary = pd.DataFrame([{
        "threshold_sqrt2_minus_1": thr,
        "first_alpha_sorted": float(phase.loc[phase.weights_sorted, "alpha"].min()),
        "alphas_below": len(below), "below_with_violation": int((below.violations > 0).sum()),
        "alphas_above": len(above), "above_with_violation": int((above.violations > 0).sum()),
        "below_sorted_count": int(below.weights_sorted.sum()), "above_unsorted_count": int((~above.weights_sorted).sum())}])
    linf = run_linf_and_constants(rng)
    save_table(ce, "exp2_counterexample_2d")
    save_table(cfg.drop(columns=[]), "exp2_configurations")
    save_table(summ, "exp2_summary")
    save_table(phase_summary, "exp2_phase_transition")
    save_table(linf, "exp2_linf_and_constants")
    print(summ.to_string(index=False))
    print(phase_summary.to_string(index=False))
    print("total mismatches:", int(cfg["mismatch"].sum()), "of", len(cfg))
    print("necessity mismatches:", int((~cfg["necessity_match"]).sum()))
    print("Cor 3.3 failures:", int((~linf["ok"]).sum()), " max const error:", linf["max_constant_vector_error"].max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    main(parser.parse_args().full)
