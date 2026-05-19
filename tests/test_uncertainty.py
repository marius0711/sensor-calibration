"""
Tests for uncertainty estimation.

Key properties to verify:
- Covariance matrix is positive semi-definite (valid covariance)
- Uncertainty shrinks with more samples (law of large numbers)
- Noise-free data yields near-zero uncertainty
- Output shapes are correct
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_generator import generate_six_position_data
from six_position import calibrate
from uncertainty import estimate_uncertainty, format_uncertainty_report


def _run(bias, scale_matrix, noise_std, n_samples, seed=42):
    """Helper: generate data, calibrate, estimate uncertainty."""
    meas, _ = generate_six_position_data(
        bias=bias,
        scale_matrix=scale_matrix,
        noise_std=noise_std,
        n_samples=n_samples,
        seed=seed,
    )
    result = calibrate(meas)
    unc = estimate_uncertainty(meas, result.bias, result.scale_matrix)
    return result, unc


# ---------------------------------------------------------------------------
# Output structure tests
# ---------------------------------------------------------------------------


def test_output_keys():
    _, unc = _run(np.zeros(3), None, noise_std=0.01, n_samples=50)
    assert "bias_std" in unc
    assert "scale_std" in unc
    assert "cov_params" in unc
    assert "sigma_sq" in unc


def test_output_shapes():
    _, unc = _run(np.zeros(3), None, noise_std=0.01, n_samples=50)
    assert unc["bias_std"].shape == (3,)
    assert unc["scale_std"].shape == (3, 3)
    assert unc["cov_params"].shape == (6, 6)


def test_bias_std_positive():
    _, unc = _run(np.zeros(3), None, noise_std=0.01, n_samples=50)
    assert np.all(unc["bias_std"] > 0)


def test_scale_std_diagonal_positive():
    _, unc = _run(np.zeros(3), None, noise_std=0.01, n_samples=50)
    assert np.all(np.diag(unc["scale_std"]) > 0)


def test_cov_positive_semidefinite():
    """Covariance matrix must have non-negative eigenvalues."""
    _, unc = _run(np.zeros(3), None, noise_std=0.01, n_samples=100)
    eigenvalues = np.linalg.eigvalsh(unc["cov_params"])
    assert np.all(eigenvalues >= -1e-12), f"Negative eigenvalue: {eigenvalues.min():.2e}"


def test_cov_symmetric():
    _, unc = _run(np.zeros(3), None, noise_std=0.01, n_samples=100)
    C = unc["cov_params"]
    np.testing.assert_allclose(C, C.T, atol=1e-12)


# ---------------------------------------------------------------------------
# Uncertainty shrinks with more samples
# ---------------------------------------------------------------------------


def test_bias_std_shrinks_with_more_samples():
    """More samples → smaller uncertainty (1/√N scaling)."""
    _, unc_small = _run(np.zeros(3), None, noise_std=0.01, n_samples=20, seed=0)
    _, unc_large = _run(np.zeros(3), None, noise_std=0.01, n_samples=500, seed=0)
    assert np.all(unc_large["bias_std"] < unc_small["bias_std"]), (
        f"Expected smaller uncertainty with more samples.\n"
        f"  small: {unc_small['bias_std']}\n"
        f"  large: {unc_large['bias_std']}"
    )


def test_scale_std_shrinks_with_more_samples():
    _, unc_small = _run(np.zeros(3), None, noise_std=0.01, n_samples=20, seed=1)
    _, unc_large = _run(np.zeros(3), None, noise_std=0.01, n_samples=500, seed=1)
    small_diag = np.diag(unc_small["scale_std"])
    large_diag = np.diag(unc_large["scale_std"])
    assert np.all(large_diag < small_diag)


# ---------------------------------------------------------------------------
# Noise-free case
# ---------------------------------------------------------------------------


def test_noise_free_near_zero_uncertainty():
    """With no noise, residuals are machine-epsilon → uncertainty near zero."""
    _, unc = _run(
        np.array([0.02, -0.01, 0.03]),
        np.diag([1.01, 0.99, 1.00]),
        noise_std=0.0,
        n_samples=50,
    )
    assert np.all(unc["bias_std"] < 1e-4), f"bias_std too large: {unc['bias_std']}"
    assert np.all(np.diag(unc["scale_std"]) < 1e-4)


# ---------------------------------------------------------------------------
# sigma_sq sanity
# ---------------------------------------------------------------------------


def test_sigma_sq_positive():
    _, unc = _run(np.zeros(3), None, noise_std=0.01, n_samples=100)
    assert unc["sigma_sq"] > 0


def test_sigma_sq_larger_with_more_noise():
    """Higher sensor noise → larger residual variance."""
    _, unc_low = _run(np.zeros(3), None, noise_std=0.001, n_samples=200, seed=5)
    _, unc_high = _run(np.zeros(3), None, noise_std=0.05, n_samples=200, seed=5)
    assert unc_high["sigma_sq"] > unc_low["sigma_sq"]


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_rejects_too_few_samples():
    meas = np.ones((4, 3))
    with pytest.raises(ValueError):
        estimate_uncertainty(meas, np.zeros(3), np.eye(3))


def test_rejects_wrong_shape():
    meas = np.ones((50, 2))
    with pytest.raises(ValueError):
        estimate_uncertainty(meas, np.zeros(3), np.eye(3))


# ---------------------------------------------------------------------------
# format_uncertainty_report
# ---------------------------------------------------------------------------


def test_format_report_returns_string():
    result, unc = _run(np.zeros(3), None, noise_std=0.01, n_samples=50)
    report = format_uncertainty_report(result.bias, result.scale_matrix, unc)
    assert isinstance(report, str)
    assert "bias_x" in report
    assert "scale_x" in report
