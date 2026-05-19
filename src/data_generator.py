"""
Synthetic six-position accelerometer data generator.

Injects known bias and scale errors into clean gravity-aligned measurements
so calibration results can be validated against exact ground truth.

Sensor model:
    a_raw = inv(S) @ a_true + bias + noise

where S is the scale matrix (the quantity the calibration algorithm recovers).
"""
import csv
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

G = 9.81  # m/s²

# Six canonical static orientations: (name, true acceleration vector)
POSITIONS = [
    ("pos_x", np.array([ G,  0.0,  0.0])),
    ("neg_x", np.array([-G,  0.0,  0.0])),
    ("pos_y", np.array([ 0.0,  G,  0.0])),
    ("neg_y", np.array([ 0.0, -G,  0.0])),
    ("pos_z", np.array([ 0.0,  0.0,  G])),
    ("neg_z", np.array([ 0.0,  0.0, -G])),
]


def generate_six_position_data(
    bias: np.ndarray,
    scale_matrix: Optional[np.ndarray] = None,
    noise_std: float = 0.0,
    n_samples: int = 100,
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic raw IMU readings for six-position calibration.

    Args:
        bias:         (3,) bias vector in m/s² to inject into the raw signal.
        scale_matrix: (3,3) scale+misalignment matrix. Defaults to identity.
        noise_std:    Standard deviation of additive Gaussian noise in m/s².
        n_samples:    Number of samples per position (6 positions total).
        seed:         RNG seed for reproducibility. None = unseeded.

    Returns:
        measurements: (6 * n_samples, 3) raw accelerometer readings in m/s².
        labels:       (6 * n_samples,) position index (0–5) per sample.
    """
    if scale_matrix is None:
        scale_matrix = np.eye(3)

    S_inv = np.linalg.inv(scale_matrix)
    rng = np.random.default_rng(seed)

    all_meas = []
    all_labels = []

    for pos_idx, (_name, a_true) in enumerate(POSITIONS):
        a_nominal = S_inv @ a_true + bias
        if noise_std > 0.0:
            noise = rng.normal(0.0, noise_std, size=(n_samples, 3))
        else:
            noise = np.zeros((n_samples, 3))
        samples = a_nominal + noise
        all_meas.append(samples)
        all_labels.append(np.full(n_samples, pos_idx, dtype=int))

    return np.vstack(all_meas), np.concatenate(all_labels)


def save_csv(
    measurements: np.ndarray,
    labels: np.ndarray,
    path: Union[str, Path],
) -> None:
    """Save measurements and position labels to CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["position", "ax", "ay", "az"])
        for label, row in zip(labels, measurements):
            writer.writerow([int(label), row[0], row[1], row[2]])


def load_csv(path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
    """Load measurements from CSV. Returns (measurements, labels)."""
    measurements = []
    labels = []
    with open(Path(path), "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.append(int(row["position"]))
            measurements.append([float(row["ax"]), float(row["ay"]), float(row["az"])])
    return np.array(measurements), np.array(labels, dtype=int)
