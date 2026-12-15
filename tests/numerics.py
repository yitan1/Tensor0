"""Scale-aware residual checks for small, finite matrix test cases."""

import math

import numpy as np


def assert_matrix_residual(actual, expected):
    """Check relative Frobenius error, not the relative error of each entry."""
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.shape == b.shape and a.ndim == 2
    assert np.isfinite(a).all() and np.isfinite(b).all()
    # Empirical budget for small matrices, including iterative complex solvers.
    # Count both sides of a rectangular factorization; never scale by the result.
    limit = 16 * math.sqrt(sum(a.shape)) * np.finfo(a.dtype).eps
    dtype = np.result_type(a, b, np.float64)
    a, b = a.astype(dtype), b.astype(dtype)
    scale = np.max(np.abs(b), initial=0)
    if scale == 0:
        np.testing.assert_array_equal(a, b)
        return
    reference = b / scale
    residual = np.linalg.norm(a / scale - reference) / np.linalg.norm(reference)
    assert residual <= limit, f"{a.shape} relative Frobenius error {residual} exceeds {limit}"
