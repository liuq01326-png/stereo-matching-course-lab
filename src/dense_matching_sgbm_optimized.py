"""SGBM dense stereo with resizing and optional ground-truth evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .dense_matching_sgbm import save_preview
    from .disparity_evaluation import evaluate_disparity_arrays
except ImportError:
    from dense_matching_sgbm import save_preview
    from disparity_evaluation import evaluate_disparity_arrays


def create_sgbm(num_disparities: int, block_size: int):
    import cv2

    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * 3 * block_size**2,
        P2=32 * 3 * block_size**2,
        disp12MaxDiff=3,
        uniquenessRatio=8,
        speckleRange=16,
        speckleWindowSize=50,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def compute_optimized_sgbm(left_path: Path, right_path: Path, target_width: int | None, num_disparities: int, block_size: int):
    import cv2
    import numpy as np

    left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
    if left is None or right is None:
        raise FileNotFoundError("Could not read one or both stereo images.")

    original_h, original_w = left.shape
    if target_width and target_width < original_w:
        target_h = max(1, round(original_h * target_width / original_w))
        left_run = cv2.resize(left, (target_width, target_h), interpolation=cv2.INTER_AREA)
        right_run = cv2.resize(right, (target_width, target_h), interpolation=cv2.INTER_AREA)
        disparity_scale = original_w / target_width
    else:
        left_run, right_run = left, right
        disparity_scale = 1.0

    matcher = create_sgbm(num_disparities, block_size)
    disparity = matcher.compute(left_run, right_run).astype(np.float32) / 16.0
    return disparity * disparity_scale


def main() -> None:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, help="Optional 16-bit disparity PNG/TIF.")
    parser.add_argument("--output-npy", type=Path, default=Path("outputs/sgbm_optimized_disparity.npy"))
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--target-width", type=int, default=1024)
    parser.add_argument("--num-disparities", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=7)
    parser.add_argument("--outlier-threshold", type=float, default=10.0)
    args = parser.parse_args()

    disparity = compute_optimized_sgbm(args.left, args.right, args.target_width, args.num_disparities, args.block_size)
    args.output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_npy, disparity)
    print(f"Saved disparity array to {args.output_npy}")

    if args.preview:
        save_preview(disparity, args.preview)
    if args.ground_truth:
        metrics = evaluate_disparity_arrays(disparity, args.ground_truth, args.outlier_threshold)
        print(metrics)


if __name__ == "__main__":
    main()
