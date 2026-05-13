"""Dense stereo disparity estimation with OpenCV StereoSGBM."""

from __future__ import annotations

import argparse
from pathlib import Path


def compute_sgbm_disparity(left_path: Path, right_path: Path, num_disparities: int = 96, block_size: int = 5):
    import cv2
    import numpy as np

    if num_disparities % 16 != 0:
        raise ValueError("num_disparities must be divisible by 16.")
    left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
    if left is None or right is None:
        raise FileNotFoundError("Could not read one or both stereo images.")

    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * block_size**2,
        P2=32 * block_size**2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    return stereo.compute(left, right).astype(np.float32) / 16.0


def save_preview(disparity, output_path: Path) -> None:
    import cv2

    normalized = cv2.normalize(disparity, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    color = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), color)


def main() -> None:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output-npy", type=Path, default=Path("outputs/sgbm_disparity.npy"))
    parser.add_argument("--preview", type=Path, help="Optional color preview image path.")
    parser.add_argument("--num-disparities", type=int, default=96)
    parser.add_argument("--block-size", type=int, default=5)
    args = parser.parse_args()

    disparity = compute_sgbm_disparity(args.left, args.right, args.num_disparities, args.block_size)
    args.output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_npy, disparity)
    print(f"Saved disparity array to {args.output_npy}")
    if args.preview:
        save_preview(disparity, args.preview)


if __name__ == "__main__":
    main()
