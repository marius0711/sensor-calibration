"""
Six-position accelerometer calibration — CLI entry point.

Usage:
    # Run calibration on raw data
    python calibrate.py --input data/example_raw.csv --output results/calibration.json

    # Run calibration and save plot
    python calibrate.py --input data/example_raw.csv --output results/calibration.json \
                        --plot results/calibration.png

    # Apply existing calibration to new raw data
    python calibrate.py --apply results/calibration.json --input data/new_raw.csv \
                        --output results/corrected.csv
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_generator import load_csv, save_csv
from six_position import CalibrationResult, apply_calibration, calibrate
from uncertainty import estimate_uncertainty, format_uncertainty_report


def cmd_calibrate(args: argparse.Namespace) -> None:
    print(f"Loading raw data from: {args.input}")
    measurements, labels = load_csv(args.input)
    print(f"  {len(measurements)} samples loaded")

    print("Running six-position calibration...")
    result = calibrate(measurements)

    print("Estimating parameter uncertainty...")
    unc = estimate_uncertainty(measurements, result.bias, result.scale_matrix)

    print(f"\nResidual RMS: {result.residual_rms:.6f} m²/s⁴")
    print(format_uncertainty_report(result.bias, result.scale_matrix, unc))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        cal_dict = result.to_dict()
        cal_dict["uncertainty"] = {
            "bias_std": unc["bias_std"].tolist(),
            "scale_std": unc["scale_std"].tolist(),
        }
        with open(out, "w") as f:
            json.dump(cal_dict, f, indent=2)
        print(f"\nCalibration saved to: {out}")

    if args.plot:
        from visualize import plot_calibration
        import numpy as np
        corrected = apply_calibration(result, measurements)
        plot_calibration(measurements, corrected, save_path=args.plot, show=False)
        print(f"Plot saved to: {args.plot}")


def cmd_apply(args: argparse.Namespace) -> None:
    print(f"Loading calibration from: {args.apply}")
    result = CalibrationResult.load(args.apply)

    print(f"Loading raw data from: {args.input}")
    measurements, labels = load_csv(args.input)
    print(f"  {len(measurements)} samples loaded")

    import numpy as np
    corrected = apply_calibration(result, measurements)
    norms = np.linalg.norm(corrected, axis=1)
    print(f"Applied calibration. |a| mean: {norms.mean():.4f}  std: {norms.std():.4f}  (ideal: 9.81 m/s²)")

    if args.output:
        out = Path(args.output)
        save_csv(corrected, labels, out)
        print(f"Corrected data saved to: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Six-position accelerometer calibration tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", required=True, help="Path to raw CSV data file")
    parser.add_argument("--output", default=None, help="Output path (.json for calibration, .csv for corrected data)")
    parser.add_argument("--apply", default=None, help="Path to existing calibration.json to apply")
    parser.add_argument("--plot", default=None, help="Save before/after plot to this path (.png)")

    args = parser.parse_args()

    if args.apply:
        cmd_apply(args)
    else:
        cmd_calibrate(args)


if __name__ == "__main__":
    main()
