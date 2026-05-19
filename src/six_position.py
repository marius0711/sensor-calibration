"""
Six-position accelerometer calibration via nonlinear least squares.

Each of the 6 gravity-aligned static positions provides one scalar constraint
per sample:

    |S @ (a_raw - b)|² = g²

With diagonal S = diag(s), the system has 6 unknowns [b0, b1, b2, s0, s1, s2].
With N samples per position, the total system has 6N equations — well-conditioned
for N >= 2. scipy.optimize.least_squares (Levenberg-Marquardt) solves it.

Note on off-diagonal terms: a full 3x3 scale+misalignment matrix cannot be
uniquely recovered from 6 positions alone (rotation ambiguity). The diagonal
constraint is the standard six-position assumption. Off-diagonal calibration
requires additional positions or an external reference instrument.
"""
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from scipy.optimize import least_squares

G = 9.81  # m/s²


@dataclass
class CalibrationResult:
    """Calibration output: bias vector, scale matrix, and quality metrics."""

    bias: np.ndarray          # (3,) bias correction in m/s²
    scale_matrix: np.ndarray  # (3,3) diagonal scale matrix
    residual_rms: float        # RMS of (|a_cal|² - g²) residuals [m²/s⁴]
    n_samples: int             # total number of samples used

    def to_dict(self) -> dict:
        return {
            "bias": self.bias.tolist(),
            "scale_matrix": self.scale_matrix.tolist(),
            "residual_rms": float(self.residual_rms),
            "n_samples": self.n_samples,
            "calibration_date": date.today().isoformat(),
        }

    def save(self, path: Union[str, Path]) -> None:
        """Serialize to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CalibrationResult":
        """Load from JSON file."""
        with open(Path(path)) as f:
            d = json.load(f)
        return cls(
            bias=np.array(d["bias"]),
            scale_matrix=np.array(d["scale_matrix"]),
            residual_rms=d["residual_rms"],
            n_samples=d.get("n_samples", 0),
        )


def _pack(bias: np.ndarray, scale_diag: np.ndarray) -> np.ndarray:
    """Pack [bias, scale_diag] into flat parameter vector (length 6)."""
    return np.concatenate([bias, scale_diag])


def _unpack(params: np.ndarray) -> Tuple:
    """Unpack flat parameter vector into (bias, scale_diag)."""
    return params[:3], params[3:6]


def _residuals(params: np.ndarray, measurements: np.ndarray) -> np.ndarray:
    """
    Residual per measurement: |diag(s) @ (a - b)|² - g²

    Args:
        params:       (6,) flat array [b0,b1,b2,s0,s1,s2]
        measurements: (N, 3) raw accelerometer readings

    Returns:
        (N,) residual vector in m²/s⁴
    """
    b, s = _unpack(params)
    a_cal = (measurements - b) * s          # (N, 3) element-wise scale
    norms_sq = np.einsum("ij,ij->i", a_cal, a_cal)  # (N,) dot product per row
    return norms_sq - G ** 2


def calibrate(
    measurements: np.ndarray,
    x0: Optional[np.ndarray] = None,
) -> "CalibrationResult":
    """
    Run six-position accelerometer calibration.

    Args:
        measurements: (N, 3) raw accelerometer readings from all 6 positions.
                      Minimum 6 samples (1 per position); 100+ per position recommended.
        x0:           Initial parameter guess [b0,b1,b2,s0,s1,s2].
                      Defaults to zero bias + unit scale factors.

    Returns:
        CalibrationResult containing bias, diagonal scale_matrix, residual_rms.
    """
    if measurements.ndim != 2 or measurements.shape[1] != 3:
        raise ValueError(f"measurements must be (N, 3), got shape {measurements.shape}")
    if len(measurements) < 6:
        raise ValueError("Need at least 6 measurements (one per position)")

    if x0 is None:
        x0 = _pack(np.zeros(3), np.ones(3))

    opt = least_squares(
        _residuals,
        x0,
        args=(measurements,),
        method="lm",
        ftol=1e-14,
        xtol=1e-14,
        gtol=1e-14,
        max_nfev=5000,
    )

    bias, scale_diag = _unpack(opt.x)
    resids = _residuals(opt.x, measurements)
    rms = float(np.sqrt(np.mean(resids ** 2)))

    return CalibrationResult(
        bias=bias,
        scale_matrix=np.diag(scale_diag),
        residual_rms=rms,
        n_samples=len(measurements),
    )


def apply_calibration(
    result: "CalibrationResult",
    measurements: np.ndarray,
) -> np.ndarray:
    """
    Apply calibration to raw measurements.

    Args:
        result:       CalibrationResult from calibrate().
        measurements: (N, 3) raw accelerometer readings.

    Returns:
        (N, 3) corrected readings where each row should have norm ≈ g.
    """
    s = np.diag(result.scale_matrix)
    return (measurements - result.bias) * s
