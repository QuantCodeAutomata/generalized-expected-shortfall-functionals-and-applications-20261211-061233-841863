"""Unit tests for the generalized-ES functional (Definition 2.1, Proposition 2.2, Example 2.1, Prop. 2.3)."""
import numpy as np
import pytest

from data.generate_synthetic import adversarial_vectors, mixed_vectors
from src.ges import (alpha_grid, cumulative_weights, effective_weights, ges_minimization, ges_weighted,
                     get_distortion, interpolated_value, special_level_value)

NAMES = ["identity", "square", "cube", "sqrt", "quartic_root"]


def _names():
    return [n for n in NAMES]


@pytest.fixture(scope="module")
def vectors():
    rng = np.random.default_rng(0)
    return {n: np.concatenate([mixed_vectors(n, 40, rng), adversarial_vectors(n, rng)]) for n in (2, 3, 5, 10, 29)}


@pytest.mark.parametrize("name", NAMES)
def test_weights_nonnegative_sum_one(name):
    g = get_distortion(name)
    for n in (2, 5, 29):
        for a in np.linspace(0, 0.999, 60):
            w = effective_weights(g, n, a)
            assert (w >= 0).all() and abs(w.sum() - 1) < 1e-12


@pytest.mark.parametrize("name", NAMES)
def test_minimization_equals_weighted_form(name, vectors):
    g = get_distortion(name)
    for n, X in vectors.items():
        for a in alpha_grid(g, n):
            if a >= 1:
                continue
            v1, v2 = ges_weighted(X, g, a), ges_minimization(X, g, a)
            assert np.max(np.abs(v1 - v2) / np.maximum(1, np.abs(v2))) < 1e-9


def test_example_2_1():
    x, y = np.array([0.0, 2.0]), np.array([1.0, 1.0])
    ident, sq = get_distortion("identity"), get_distortion("square")
    assert ges_weighted(x, ident, 0.0) == pytest.approx(1.0) and ges_weighted(y, ident, 0.0) == pytest.approx(1.0)
    assert ges_weighted(x, sq, 0.0) == pytest.approx(1.5) and ges_weighted(y, sq, 0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("name", NAMES)
def test_monotone_in_alpha_and_endpoints(name, vectors):
    g = get_distortion(name)
    X = vectors[5]
    alphas = np.linspace(0, 1, 201)
    vals = np.array([ges_weighted(X, g, a) if a < 1 else np.abs(X).max(axis=-1) for a in alphas])
    assert (np.diff(vals, axis=0) >= -1e-12).all()
    c = np.diff(cumulative_weights(g, 5))
    assert np.allclose(vals[0], np.sort(np.abs(X), axis=-1) @ c)
    assert np.allclose(vals[-1], np.abs(X).max(axis=-1))


def test_comparison_chain(vectors):
    sq, idt, rt = (get_distortion(n) for n in ("square", "identity", "sqrt"))
    for n, X in vectors.items():
        for a in np.linspace(0, 0.99, 25):
            assert (ges_weighted(X, sq, a) >= ges_weighted(X, idt, a) - 1e-12).all()
            assert (ges_weighted(X, idt, a) >= ges_weighted(X, rt, a) - 1e-12).all()


@pytest.mark.parametrize("name", ["identity", "square", "sqrt"])
def test_special_levels_and_interpolation(name, vectors):
    g = get_distortion(name)
    n, X = 10, vectors[10]
    for j in range(1, n - 1):
        a_j, a_j1 = g(j / n), g((j + 1) / n)
        if not a_j < a_j1 < 1:
            continue
        assert np.allclose(ges_weighted(X, g, a_j), special_level_value(X, g, j))
        a = 0.5 * (a_j + a_j1)
        assert np.allclose(ges_weighted(X, g, a), interpolated_value(X, g, a, j))


def test_edge_cases():
    g = get_distortion("square")
    assert ges_weighted(np.zeros(4), g, 0.3) == 0
    assert ges_weighted(np.array([-3.0]), g, 0.3) == pytest.approx(3.0)
