"""Tests for norm characterization (Theorem 3.1, Cor. 3.2/3.3) and the dual norm (Lemma 3.4, Prop. 3.5, Cor. 3.6)."""
import numpy as np
import pytest

from data.generate_synthetic import mixed_vectors, sparse_vectors
from src.dual import (dual_closed_form, dual_lp, dual_owl, dual_standard_es, halfspace_matrix)
from src.ges import cumulative_weights, effective_weights, ges_from_weights, get_distortion
from src.norm_checks import (check_configuration, constant_vector_error, linf_reduction_check,
                             necessity_violations, phase_transition_scan, predicted_necessity_ks,
                             violation_ratio, weights_sorted)


@pytest.mark.parametrize("name", ["identity", "square", "cube"])
def test_convex_distortions_give_sorted_weights(name):
    g = get_distortion(name)
    for n in (2, 5, 10, 29):
        for a in np.linspace(0, 0.99, 40):
            assert weights_sorted(effective_weights(g, n, a))


def test_sqrt_2d_counterexample_and_threshold():
    g = get_distortion("sqrt")
    w = effective_weights(g, 2, 0.0)
    x, y = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert ges_from_weights(x + y, w) == pytest.approx(1.0)
    assert ges_from_weights(x, w) + ges_from_weights(y, w) == pytest.approx(2 * (1 - 1 / np.sqrt(2)))
    thr = np.sqrt(2) - 1
    assert not weights_sorted(effective_weights(g, 2, thr - 1e-3))
    assert weights_sorted(effective_weights(g, 2, thr + 1e-3))
    assert np.allclose(effective_weights(g, 2, thr), [0.5, 0.5])


def test_necessity_construction_matches_weight_ordering():
    for name, a in [("sqrt", 0.0), ("sqrt", 0.3), ("quartic_root", 0.1), ("square", 0.1)]:
        w = effective_weights(get_distortion(name), 5, a)
        assert necessity_violations(5, w) == predicted_necessity_ks(w)


def test_predicted_status_matches_empirical_status():
    rng = np.random.default_rng(1)
    for name, a in [("identity", 0.2), ("square", 0.0), ("sqrt", 0.0), ("sqrt", 0.9)]:
        res = check_configuration(name, 3, a, rng, n_vectors=500, n_pairs=2000)
        assert res["predicted_norm"] == res["empirical_norm"]


def test_phase_transition_scan():
    df = phase_transition_scan(np.linspace(0, 0.99, 100), 2000, np.random.default_rng(0))
    thr = np.sqrt(2) - 1
    assert (df.loc[df.alpha < thr - 1e-6, "violations"] > 0).all()
    assert (df.loc[df.alpha >= thr + 1e-6, "violations"] == 0).all()


@pytest.mark.parametrize("name", ["identity", "square", "sqrt"])
def test_linf_reduction_and_constant_vectors(name):
    g = get_distortion(name)
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 6))
    C = cumulative_weights(g, 6)
    for a in (float(C[5]) - 0.01, float(C[5]), 0.5 * (C[5] + 1), 0.999):
        assert linf_reduction_check(name, 6, a, X)["ok"]
    for c in (-2, -0.3, 1, 5):
        assert constant_vector_error(name, 6, 0.3, c) < 1e-12


@pytest.mark.parametrize("name,n", [("identity", 3), ("square", 3), ("cube", 3), ("square", 4), ("sqrt", 3)])
def test_dual_closed_form_equals_lp_and_owl(name, n):
    g = get_distortion(name)
    rng = np.random.default_rng(3)
    Y = np.concatenate([mixed_vectors(n, 15, rng), sparse_vectors(n, 5, rng)])
    for a in (0.0, 0.2, 0.5, 0.8, 0.95):
        w = effective_weights(g, n, a)
        if not weights_sorted(w):
            continue
        A = halfspace_matrix(w)
        cf, owl = dual_closed_form(Y, g, a), dual_owl(Y, g, a)
        assert np.allclose(cf, owl, atol=1e-12)
        for y, d in zip(Y, cf):
            val, xs = dual_lp(y, A)
            assert abs(val - d) <= 1e-7 * max(1, d)
            assert ges_from_weights(xs, w) == pytest.approx(1.0, abs=1e-6)  # Hoelder tight at optimum


def test_standard_es_dual_and_l1_dual_for_large_alpha():
    g = get_distortion("identity")
    Y = np.random.default_rng(4).normal(size=(100, 7))
    for a in (0.0, 0.3, 0.7):
        assert np.allclose(dual_closed_form(Y, g, a), dual_standard_es(Y, a))
    for a in (6 / 7, 0.95, 0.999):
        assert np.allclose(dual_closed_form(Y, g, a), np.abs(Y).sum(axis=1))


def test_hoelder_inequality():
    rng = np.random.default_rng(5)
    g = get_distortion("square")
    X, Y = rng.normal(size=(500, 5)), rng.standard_t(3, size=(500, 5))
    for a in (0.0, 0.4, 0.9):
        w = effective_weights(g, 5, a)
        assert (np.sum(X * Y, axis=1) <= dual_closed_form(Y, g, a) * ges_from_weights(X, w) + 1e-9).all()
