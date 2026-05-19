# sensor-calibration

Six-position accelerometer calibration pipeline in Python. Recovers bias and scale factors from static gravity-aligned measurements, estimates parameter uncertainty, and produces a before/after diagnostic plot.

Part of a three-project robotics sensing portfolio:

| Project | Description |
|---|---|
| [imu-kalman-filter](https://github.com/marius0711/imu-kalman-filter) | EKF orientation estimation with Allan deviation noise characterization |
| [ros2-imu-fusion](https://github.com/marius0711/ros2-imu-fusion) | ROS2 node wrapping the EKF for live sensor fusion |
| **sensor-calibration** (this repo) | Calibration pipeline — output feeds directly into EKF noise matrices |

The three projects form a chain: calibration parameters inform the EKF priors, which run inside the ROS2 node.

---

## Algorithm

The sensor model is:

```
a_calibrated = diag(s) @ (a_raw - b)
```

where `b` is a 3-element bias vector and `s` is a diagonal scale vector. The six-position method places the sensor in six static orientations (±X, ±Y, ±Z facing gravity) and enforces the constraint that the calibrated magnitude must equal g = 9.81 m/s² in each position:

```
|diag(s) @ (a_raw - b)|² = g²
```

With 100 samples per position this yields 600 equations for 6 unknowns — a well-conditioned nonlinear least-squares problem solved via Levenberg-Marquardt (`scipy.optimize.least_squares`).

Parameter uncertainty is estimated from the Jacobian at the optimal solution:

```
Cov(p) ≈ σ² * (JᵀJ)⁻¹
```

![Calibration result](docs/calibration.png)

Left: acceleration vector endpoints before (red) and after (blue) calibration — correctly calibrated vectors lie on the reference sphere at radius g. Right: distribution of |a| − g residuals, RMS reduced from 0.1736 to 0.0050 m/s².

---

## Project structure

```
sensor-calibration/
├── src/
│   ├── data_generator.py   # synthetic 6-position data with injected errors
│   ├── six_position.py     # calibration algorithm
│   ├── uncertainty.py      # covariance from residual Jacobian
│   └── visualize.py        # before/after diagnostic plot
├── tests/
│   ├── test_six_position.py
│   └── test_uncertainty.py
├── data/
│   └── example_raw.csv     # synthetic dataset (bias + scale errors injected)
├── results/                # git-ignored
├── calibrate.py            # CLI entry point
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/marius0711/sensor-calibration
cd sensor-calibration
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

Run calibration on the included example dataset:

```bash
python calibrate.py --input data/example_raw.csv --output results/calibration.json
```

Save the diagnostic plot:

```bash
python calibrate.py --input data/example_raw.csv \
                    --output results/calibration.json \
                    --plot results/calibration.png
```

Apply an existing calibration to new raw data:

```bash
python calibrate.py --apply results/calibration.json \
                    --input data/new_raw.csv \
                    --output results/corrected.csv
```

---

## Output format

`calibration.json`:

```json
{
  "bias": [0.0498, -0.0301, 0.0199],
  "scale_matrix": [[1.0200, 0.0, 0.0], [0.0, 0.9800, 0.0], [0.0, 0.0, 1.0100]],
  "uncertainty": {
    "bias_std": [0.0003, 0.0003, 0.0003],
    "scale_std": [[0.00003, 0.0, 0.0], ...]
  },
  "residual_rms": 0.000412,
  "calibration_date": "2026-05-19"
}
```

---

## Tests

```bash
pytest tests/ -v
```

34 tests across two modules. The core strategy: inject known bias and scale errors into synthetic data, calibrate, and verify exact parameter recovery. Because ground truth is known, a failing test is unambiguously an algorithm failure.

```
tests/test_six_position.py   20 passed
tests/test_uncertainty.py    14 passed
```

Key test cases:

- Noise-free bias recovery: `atol=1e-6`
- Noise-free scale recovery: `atol=1e-6`
- Noise-robust recovery (5 mg noise, 200 samples/position): `atol=0.01`
- Covariance matrix positive semi-definite
- Uncertainty shrinks monotonically with more samples

---

## Synthetic data

The example dataset (`data/example_raw.csv`) uses injected errors representative of a MEMS accelerometer after prolonged storage:

- Bias: [+0.05, -0.03, +0.02] m/s²
- Scale factors: [1.02, 0.98, 1.01]
- Noise std: 0.005 m/s² (≈ 0.5 mg, typical ADIS16448)
- 100 samples per position, 6 positions

These parameters are chosen to be detectable but not obvious — the kind of error that degrades EKF performance without triggering obvious divergence.

---

## Connection to EKF

The calibration output maps directly to two places in [imu-kalman-filter](https://github.com/marius0711/imu-kalman-filter):

- `bias` initializes the EKF bias state prior `[bx, by, bz]`
- `bias_std` sets the diagonal of the initial bias covariance `P[4:7, 4:7]`
- `scale_matrix` is applied to raw readings before they enter the EKF prediction step

Without this calibration step, the EKF absorbs the systematic bias into its state estimate, which degrades convergence speed and steady-state accuracy.
