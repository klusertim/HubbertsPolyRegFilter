"""Forsythe orthogonal polynomial fitting."""
from __future__ import annotations

import numpy as np
from functools import lru_cache

def _forsythe_basis(x: np.ndarray, degree: int) -> np.ndarray:
    """Build normalized Forsythe orthogonal basis values through ``degree``."""
    x = np.asarray(x, dtype=float)
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
        raise ValueError("Polynomial degree must be an integer")
    if x.ndim != 1 or x.size < max(2, degree + 1):
        raise ValueError("There must be at least degree + 1 pulse samples")
    if degree < 0:
        raise ValueError("Polynomial degree must be non-negative")
    if not np.isfinite(x).all() or np.ptp(x) == 0:
        raise ValueError("Pulse coordinates must be finite and nonconstant")
    scaled = 2.0 * (x - x.min()) / (x.max() - x.min()) - 1.0
    basis = np.zeros((x.size, degree + 1), dtype=float)
    previous = np.zeros(x.size, dtype=float)
    current = np.ones(x.size, dtype=float)
    current /= np.linalg.norm(current)
    basis[:, 0] = current
    beta = 0.0
    for order in range(1, degree + 1):
        alpha = float(np.dot(scaled * current, current))
        next_vector = (scaled - alpha) * current - beta * previous
        # Reorthogonalize twice: the three-term recurrence alone loses
        # orthogonality for high orders.
        for _ in range(2):
            next_vector -= basis[:, :order] @ (basis[:, :order].T @ next_vector)
        norm = np.linalg.norm(next_vector)
        if norm <= np.finfo(float).eps:
            raise ValueError("Pulse coordinates cannot form the requested basis")
        previous, current = current, next_vector / norm
        beta = float(np.dot(scaled * previous, current))
        basis[:, order] = current
    return basis


@lru_cache(maxsize=128)
def polynomial_basis(sample_count: int, degree: int) -> np.ndarray:
    """Cached, read-only orthonormal basis on a contiguous pulse grid."""
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
        raise ValueError("Polynomial degree must be an integer")
    if sample_count < 2 or not 0 <= degree < sample_count:
        raise ValueError("Require at least two samples and 0 <= degree < sample_count")
    basis = _forsythe_basis(np.arange(sample_count, dtype=float), degree)
    basis.setflags(write=False)
    return basis


def polynomial_projection(samples: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the polynomial projection and residual of real or complex data.

    Inputs are already contiguous pulse slots. Missing values must be handled
    by the reader/canonical-block selection. They are never compressed here.
    """
    values = np.asarray(samples)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Polynomial fitting requires a finite one-dimensional sequence")
    basis = polynomial_basis(len(values), degree)
    fitted = basis @ (basis.T @ values)
    return fitted, values - fitted
