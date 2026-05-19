"""
Calibration result visualization.

Two-panel figure:
  Left  — 3D scatter of acceleration vector endpoints before and after
           calibration. Correctly calibrated vectors all lie on a sphere
           of radius g = 9.81 m/s².
  Right — Histogram of |a| - g residuals before and after, showing the
           reduction in spread and bias.
"""
from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np

G = 9.81


def _sphere_mesh(radius: float, n: int = 30):
    """Return (X, Y, Z) meshes for a wireframe sphere."""
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones(n), np.cos(v))
    return x, y, z


def plot_calibration(
    raw: np.ndarray,
    calibrated: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Generate calibration before/after figure.

    Args:
        raw:        (N, 3) raw accelerometer readings in m/s².
        calibrated: (N, 3) calibrated readings in m/s².
        save_path:  If given, save figure to this path (PNG).
        show:       If True, call plt.show().

    Returns:
        matplotlib Figure object.
    """
    norms_raw = np.linalg.norm(raw, axis=1)
    norms_cal = np.linalg.norm(calibrated, axis=1)

    fig = plt.figure(figsize=(13, 5))
    fig.suptitle("Six-Position Accelerometer Calibration", fontsize=13, y=1.01)

    # --- Left: 3D sphere plot ---
    ax3d = fig.add_subplot(121, projection="3d")

    # Reference sphere
    sx, sy, sz = _sphere_mesh(G)
    ax3d.plot_wireframe(sx, sy, sz, color="gray", alpha=0.15, linewidth=0.5)

    # Subsample for readability if many points
    idx = np.arange(len(raw))
    if len(idx) > 300:
        idx = np.random.default_rng(0).choice(len(raw), 300, replace=False)

    ax3d.scatter(
        raw[idx, 0], raw[idx, 1], raw[idx, 2],
        c="tomato", s=12, alpha=0.6, label="Raw"
    )
    ax3d.scatter(
        calibrated[idx, 0], calibrated[idx, 1], calibrated[idx, 2],
        c="steelblue", s=12, alpha=0.6, label="Calibrated"
    )

    ax3d.set_xlabel("ax (m/s²)")
    ax3d.set_ylabel("ay (m/s²)")
    ax3d.set_zlabel("az (m/s²)")
    ax3d.set_title("Acceleration vectors\n(should lie on sphere r = g)")
    ax3d.legend(loc="upper left", fontsize=8)

    # --- Right: residual histogram ---
    ax2 = fig.add_subplot(122)

    res_raw = norms_raw - G
    res_cal = norms_cal - G

    bins = np.linspace(
        min(res_raw.min(), res_cal.min()) - 0.01,
        max(res_raw.max(), res_cal.max()) + 0.01,
        50,
    )

    ax2.hist(res_raw, bins=bins, color="tomato", alpha=0.65, label="Raw", density=True)
    ax2.hist(res_cal, bins=bins, color="steelblue", alpha=0.65, label="Calibrated", density=True)

    ax2.axvline(0, color="black", linewidth=1.0, linestyle="--", label="Ideal (0)")

    rms_raw = float(np.sqrt(np.mean(res_raw ** 2)))
    rms_cal = float(np.sqrt(np.mean(res_cal ** 2)))
    ax2.set_title(
        f"|a| − g residuals\n"
        f"RMS before: {rms_raw:.4f}  |  after: {rms_cal:.4f}  m/s²"
    )
    ax2.set_xlabel("|a| − g  (m/s²)")
    ax2.set_ylabel("Density")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig
