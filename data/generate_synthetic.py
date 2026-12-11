"""Synthetic vectors for the numerical verifications of Sections 2-3 (no external data)."""
from __future__ import annotations

import numpy as np

from src import config


def random_vectors(n: int, count: int, distribution: str, rng: np.random.Generator) -> np.ndarray:
    """Return a (count, n) array drawn from a Gaussian, uniform on [-1, 1] or Student-t law."""
    if distribution == "gaussian":
        return rng.standard_normal((count, n))
    if distribution == "uniform":
        return rng.uniform(-1.0, 1.0, size=(count, n))
    if distribution == "student_t":
        return rng.standard_t(config.EXP1_STUDENT_DF, size=(count, n))
    raise ValueError(f"unknown distribution {distribution!r}")


def mixed_vectors(n: int, count: int, rng: np.random.Generator) -> np.ndarray:
    """Equal shares of Gaussian, uniform and heavy-tailed vectors, shape (count, n)."""
    parts = []
    base, rem = divmod(count, len(config.EXP1_DISTRIBUTIONS))
    for k, dist in enumerate(config.EXP1_DISTRIBUTIONS):
        parts.append(random_vectors(n, base + (1 if k < rem else 0), dist, rng))
    return np.concatenate(parts, axis=0)


def adversarial_vectors(n: int, rng: np.random.Generator) -> np.ndarray:
    """Vectors with ties, zeros, a dominant component, constants and sign patterns, shape (m, n)."""
    out = [np.zeros(n), np.ones(n), -np.ones(n), np.full(n, 2.5)]
    tied = rng.integers(1, 4, size=n).astype(float) * rng.choice([-1.0, 1.0], size=n)
    out.append(tied)
    sparse = np.zeros(n)
    sparse[rng.integers(0, n)] = 3.0
    out.append(sparse)
    dominant = rng.standard_normal(n) * 0.01
    dominant[rng.integers(0, n)] = 1e3
    out.append(dominant)
    half_zero = rng.standard_normal(n)
    half_zero[: n // 2] = 0.0
    out.append(half_zero)
    out.append(np.where(np.arange(n) % 2 == 0, 1.0, -1.0))
    return np.stack(out)


def sparse_vectors(n: int, count: int, rng: np.random.Generator) -> np.ndarray:
    """Gaussian vectors with a random half of the components set to zero and some tied magnitudes."""
    x = rng.standard_normal((count, n))
    x[rng.random((count, n)) < 0.4] = 0.0
    ties = rng.random((count, n)) < 0.2
    x[ties] = np.sign(x[ties] + 1e-300) * 1.0
    return x


def necessity_pair(n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectors of the necessity proof of Theorem 3.1.

    x has ones in positions 1..k; y equals x with the k-th one moved to position k+1 (1 <= k <= n-1).
    """
    if not 1 <= k <= n - 1:
        raise ValueError("k must satisfy 1 <= k <= n-1")
    x = np.zeros(n)
    x[:k] = 1.0
    y = np.zeros(n)
    y[: k - 1] = 1.0
    y[k] = 1.0
    return x, y
