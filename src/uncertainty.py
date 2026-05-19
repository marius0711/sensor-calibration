"""
Uncertainty estimation for six-position calibration results.

Method: after convergence of least_squares, the parameter covariance is

    Cov(p) ≈ σ² * (JᵀJ)⁻¹

where J is the Jacobian of residuals at the optimal solution and σ² is
estimated from the residuals:

    σ² = sum(r²) / (n_samples - n_params)

This is the standard linear-approximation covariance for nonlinear
least-squares (identical to what scipy reports internally). It assumes
the residuals are zero-mean Gaussian noise — a reasonable assumption
for averaged static IMU measurements.

The resulting std deviations give practical uncertainty bounds:
- bias_std[i] ≈ 1σ uncertainty on bias[i] in m/s²
- scale_std[i] ≈ 1σ uncertainty on scale_matrix[i,i] (dimensionless)
"""
from typing import Dict, Optional

import numpy as np
from scipy.optimize import least_squares

G = 9.81
N_PARAMS = 6  # [b0, b1, b2, s0, s1, s2]


def _pack(bias: np.ndarray, scale_diag: np.ndarray) -> np.ndarray:
    return np.concatenate([bias, scale_diag])


def _residuals(params: np.ndarray, measurements: np.ndarray) -> np.ndarray:
    b = params[:3]
    s = params[3:6]
    a_cal = (measurements - b) * s
    return np.einsum("ij,ij->i", a_cal, a_cal) - G ** 2


def estimate_uncertainty(
    measurements: np.ndarray,
    bias: np.ndarray,
    scale_matrix: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Estimate 1σ parameter uncertainty from calibration residuals.

    Args:
        measurements: (N, 3) raw accelerometer readings used for calibration.
        bias:         (3,) recovered bias vector.
        scale_matrix: (3,3) recovered diagonal scale matrix.

    Returns:
        dict with keys:
            "bias_std"    — (3,) 1σ uncertainty on each bias component [m/s²]
            "scale_std"   — (3,3) 1σ uncertainty on scale_matrix (off-diag = 0)
            "cov_params"  — (6,6) full parameter covariance matrix
            "sigma_sq"    — scalar residual variance estimate [m⁴/s⁸]
    """
    if measurements.shape[1] != 3:
        raise ValueError("measurements must be (N, 3)")
    n = len(measurements)
    if n <= N_PARAMS:
        raise ValueError(
            f"Need more than {N_PARAMS} samples to estimate uncertainty, got {n}"
        )

    scale_diag = np.diag(scale_matrix)
    params_opt = _pack(bias, scale_diag)

    # Re-run optimizer to get the Jacobian at the solution
    opt = least_squares(
        _residuals,
        params_opt,
        args=(measurements,),
        method="lm",
        ftol=1e-14,
        xtol=1e-14,
        gtol=1e-14,
        max_nfev=5000,
    )

    J = opt.jac  # (N, 6) — finite-difference Jacobian from lm

    # Residual variance: σ² = SSR / (n - p)
    ssr = float(np.dot(opt.fun, opt.fun))
    sigma_sq = ssr / (n - N_PARAMS)

    # Parameter covariance: Cov = σ² * (JᵀJ)⁻¹
    JtJ = J.T @ J
    try:
        cov = sigma_sq * np.linalg.inv(JtJ)
    except np.linalg.LinAlgError:
        # Fallback: pseudo-inverse if JᵀJ is singular (underdetermined system)
        cov = sigma_sq * np.linalg.pinv(JtJ)

    param_std = np.sqrt(np.abs(np.diag(cov)))

    bias_std = param_std[:3]
    scale_std_diag = param_std[3:6]

    return {
        "bias_std": bias_std,
        "scale_std": np.diag(scale_std_diag),
        "cov_params": cov,
        "sigma_sq": sigma_sq,
    }


def format_uncertainty_report(
    bias: np.ndarray,
    scale_matrix: np.ndarray,
    uncertainty: Dict[str, np.ndarray],
) -> str:
    """Return a human-readable uncertainty summary string."""
    b = bias
    bs = uncertainty["bias_std"]
    s = np.diag(scale_matrix)
    ss = np.diag(uncertainty["scale_std"])
    lines = [
        "Calibration uncertainty (1σ):",
        f"  bias_x = {b[0]:+.5f} ± {bs[0]:.5f} m/s²",
        f"  bias_y = {b[1]:+.5f} ± {bs[1]:.5f} m/s²",
        f"  bias_z = {b[2]:+.5f} ± {bs[2]:.5f} m/s²",
        f"  scale_x = {s[0]:.5f} ± {ss[0]:.5f}",
        f"  scale_y = {s[1]:.5f} ± {ss[1]:.5f}",
        f"  scale_z = {s[2]:.5f} ± {ss[2]:.5f}",
        f"  σ² (residual variance) = {uncertainty['sigma_sq']:.4e} m⁴/s⁸",
    ]
    return "\n".join(lines)
