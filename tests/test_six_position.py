"""
Tests for six-position accelerometer calibration.

Strategy: inject known bias and scale errors into clean synthetic data,
run calibration, verify exact parameter recovery. Because we control
ground truth, test failure means algorithm failure — not measurement noise.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_generator import (
    G,
    generate_six_position_data,
    load_csv,
    save_csv,
)
from six_position import CalibrationResult, apply_calibration, calibrate

# ---------------------------------------------------------------------------
# data_generator tests
# ---------------------------------------------------------------------------


def test_generator_output_shape():
    meas, labels = generate_six_position_data(bias=np.zeros(3), n_samples=50)
    assert meas.shape == (300, 3)
    assert labels.shape == (300,)


def test_generator_six_positions_present():
    meas, labels = generate_six_position_data(bias=np.zeros(3), n_samples=10)
    assert sorted(np.unique(labels).tolist()) == [0, 1, 2, 3, 4, 5]


def test_generator_no_noise_magnitude():
    """Zero bias, identity scale, no noise: every sample must have |a| = g."""
    meas, _ = generate_six_position_data(bias=np.zeros(3), noise_std=0.0, n_samples=5)
    norms = np.linalg.norm(meas, axis=1)
    np.testing.assert_allclose(norms, G, atol=1e-10)


def test_generator_bias_shifts_reading():
    """Known bias must appear as a constant offset in each raw reading."""
    bias = np.array([0.1, -0.05, 0.2])
    meas, labels = generate_six_position_data(bias=bias, noise_std=0.0, n_samples=5)
    # pos_z position (index 4): a_true = [0, 0, g] → a_raw = [0.1, -0.05, g + 0.2]
    pos_z = meas[labels == 4]
    expected = np.array([0.1, -0.05, G + 0.2])
    np.testing.assert_allclose(pos_z[0], expected, atol=1e-10)


def test_generator_scale_applied():
    """Diagonal scale matrix must be inverted correctly in raw data."""
    S = np.diag([1.1, 0.95, 1.0])
    meas, labels = generate_six_position_data(
        bias=np.zeros(3), scale_matrix=S, noise_std=0.0, n_samples=5
    )
    # pos_x (index 0): a_true=[g,0,0] → a_raw = [g/1.1, 0, 0]
    pos_x = meas[labels == 0]
    np.testing.assert_allclose(pos_x[0, 0], G / 1.1, rtol=1e-6)
    np.testing.assert_allclose(pos_x[0, 1:], 0.0, atol=1e-10)


def test_generator_noise_magnitude():
    """Injected noise std must match measured std within a single position."""
    meas, labels = generate_six_position_data(
        bias=np.zeros(3), noise_std=0.01, n_samples=5000, seed=0
    )
    # Measure within pos_x only: all samples share same mean → pure noise std
    pos0 = meas[labels == 0]
    for axis in range(3):
        measured = np.std(pos0[:, axis])
        assert abs(measured - 0.01) < 0.002, \
            f"axis {axis}: measured std {measured:.4f}, expected ~0.01"


# ---------------------------------------------------------------------------
# calibration algorithm tests
# ---------------------------------------------------------------------------


def test_bias_recovery_noise_free():
    """Exact bias must be recovered from noise-free data."""
    known_bias = np.array([0.05, -0.03, 0.02])
    meas, _ = generate_six_position_data(bias=known_bias, noise_std=0.0, n_samples=50)
    result = calibrate(meas)
    np.testing.assert_allclose(result.bias, known_bias, atol=1e-6)


def test_scale_recovery_diagonal_noise_free():
    """Diagonal scale factors must be recovered exactly from noise-free data."""
    S = np.diag([1.05, 0.97, 1.02])
    meas, _ = generate_six_position_data(
        bias=np.zeros(3), scale_matrix=S, noise_std=0.0, n_samples=50
    )
    result = calibrate(meas)
    np.testing.assert_allclose(result.scale_matrix, S, atol=1e-6)


def test_combined_bias_and_scale_recovery():
    """Both bias and scale must be recovered simultaneously (noise-free)."""
    known_bias = np.array([0.03, -0.02, 0.04])
    S = np.diag([1.02, 0.98, 1.01])
    meas, _ = generate_six_position_data(
        bias=known_bias, scale_matrix=S, noise_std=0.0, n_samples=50
    )
    result = calibrate(meas)
    np.testing.assert_allclose(result.bias, known_bias, atol=1e-6)
    np.testing.assert_allclose(result.scale_matrix, S, atol=1e-6)


def test_identity_case_no_error():
    """Zero bias + identity scale: calibration must return trivial solution."""
    meas, _ = generate_six_position_data(bias=np.zeros(3), noise_std=0.0, n_samples=50)
    result = calibrate(meas)
    np.testing.assert_allclose(result.bias, np.zeros(3), atol=1e-8)
    np.testing.assert_allclose(result.scale_matrix, np.eye(3), atol=1e-8)


def test_residual_rms_noise_free():
    """RMS residual must be near machine epsilon for noise-free data."""
    meas, _ = generate_six_position_data(
        bias=np.array([0.01, 0.02, -0.01]), noise_std=0.0, n_samples=50
    )
    result = calibrate(meas)
    assert result.residual_rms < 1e-8, f"rms={result.residual_rms:.2e}, expected < 1e-8"


def test_apply_calibration_corrects_norms():
    """Applying calibration must produce vectors with norm ≈ g."""
    known_bias = np.array([0.1, -0.05, 0.07])
    S = np.diag([1.03, 0.97, 1.00])
    meas, _ = generate_six_position_data(
        bias=known_bias, scale_matrix=S, noise_std=0.0, n_samples=20
    )
    result = calibrate(meas)
    corrected = apply_calibration(result, meas)
    norms = np.linalg.norm(corrected, axis=1)
    np.testing.assert_allclose(norms, G, atol=1e-4)


def test_noise_robust_bias_recovery():
    """Bias must be recovered within 10 mg under realistic sensor noise."""
    known_bias = np.array([0.05, -0.03, 0.02])
    meas, _ = generate_six_position_data(
        bias=known_bias, noise_std=0.005, n_samples=200, seed=7
    )
    result = calibrate(meas)
    np.testing.assert_allclose(result.bias, known_bias, atol=0.01)


def test_noise_robust_scale_recovery():
    """Scale factors must be recovered within 1% under realistic sensor noise."""
    S = np.diag([1.05, 0.97, 1.02])
    meas, _ = generate_six_position_data(
        bias=np.zeros(3), scale_matrix=S, noise_std=0.005, n_samples=200, seed=13
    )
    result = calibrate(meas)
    np.testing.assert_allclose(result.scale_matrix, S, atol=0.01)


def test_large_bias_recovery():
    """Recovery should work for biases up to ±0.5 g range."""
    known_bias = np.array([0.5, -0.4, 0.3])
    meas, _ = generate_six_position_data(bias=known_bias, noise_std=0.0, n_samples=50)
    result = calibrate(meas)
    np.testing.assert_allclose(result.bias, known_bias, atol=1e-5)


def test_n_samples_field():
    meas, _ = generate_six_position_data(bias=np.zeros(3), n_samples=30)
    result = calibrate(meas)
    assert result.n_samples == 180  # 6 * 30


# ---------------------------------------------------------------------------
# serialization tests
# ---------------------------------------------------------------------------


def test_save_and_load_json(tmp_path):
    """JSON round-trip must preserve bias and scale_matrix exactly."""
    meas, _ = generate_six_position_data(bias=np.array([0.01, 0.02, -0.01]))
    result = calibrate(meas)
    path = tmp_path / "cal.json"
    result.save(path)
    loaded = CalibrationResult.load(path)
    np.testing.assert_allclose(loaded.bias, result.bias, atol=1e-12)
    np.testing.assert_allclose(loaded.scale_matrix, result.scale_matrix, atol=1e-12)


def test_csv_roundtrip(tmp_path):
    """CSV round-trip must preserve all measurements and labels exactly."""
    meas, labels = generate_six_position_data(bias=np.zeros(3), n_samples=5)
    path = tmp_path / "data.csv"
    save_csv(meas, labels, path)
    meas2, labels2 = load_csv(path)
    np.testing.assert_allclose(meas2, meas, atol=1e-12)
    np.testing.assert_array_equal(labels2, labels)


# ---------------------------------------------------------------------------
# input validation
# ---------------------------------------------------------------------------


def test_calibrate_rejects_wrong_shape():
    with pytest.raises(ValueError):
        calibrate(np.ones((10, 2)))  # wrong number of columns


def test_calibrate_rejects_too_few_samples():
    with pytest.raises(ValueError):
        calibrate(np.ones((3, 3)))  # less than 6 samples
