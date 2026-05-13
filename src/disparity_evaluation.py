"""Evaluate predicted disparity maps against encoded ground-truth disparity."""

from __future__ import annotations

import argparse
from pathlib import Path


def load_disparity(path: Path):
    import cv2
    import numpy as np

    if path.suffix.lower() == ".npy":
        return np.load(path).astype("float32")
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim > 2:
        image = image.squeeze()
    return image.astype("float32")


def load_ground_truth_disparity(path: Path, encoding_scale: float):
    return load_disparity(path) / encoding_scale


def evaluate_disparity_arrays(predicted, ground_truth_path: Path, outlier_threshold: float = 10.0, encoding_scale: float = 256.0):
    import cv2
    import numpy as np

    gt = load_ground_truth_disparity(ground_truth_path, encoding_scale)
    if predicted.ndim > 2:
        predicted = predicted.squeeze()
    if predicted.shape != gt.shape:
        predicted = cv2.resize(predicted, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)

    valid_gt = gt > 0
    error = np.abs(predicted - gt)
    valid = valid_gt & (error <= outlier_threshold)
    valid_errors = error[valid]
    if valid_errors.size == 0:
        return {"mae_px": float("nan"), "valid_pixels": 0, "completeness": 0.0}
    return {
        "mae_px": float(valid_errors.mean()),
        "valid_pixels": int(valid_errors.size),
        "completeness": float(valid_errors.size / predicted.size),
    }


def evaluate_disparity_files(predicted_path: Path, ground_truth_path: Path, outlier_threshold: float, encoding_scale: float):
    predicted = load_disparity(predicted_path)
    return evaluate_disparity_arrays(predicted, ground_truth_path, outlier_threshold, encoding_scale)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predicted", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--outlier-threshold", type=float, default=10.0)
    parser.add_argument("--encoding-scale", type=float, default=256.0, help="Scale used by 16-bit disparity PNG ground truth.")
    args = parser.parse_args()

    metrics = evaluate_disparity_files(args.predicted, args.ground_truth, args.outlier_threshold, args.encoding_scale)
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
