"""LoFTR-based deep sparse matching with RANSAC verification."""

from __future__ import annotations

import argparse
from pathlib import Path


def load_loftr(device_name: str = "auto", pretrained: str = "outdoor"):
    import torch
    import kornia.feature as KF

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    matcher = KF.LoFTR(pretrained=pretrained).to(device).eval()
    return matcher, device


def match_loftr(left_path: Path, right_path: Path, scale_percent: float, min_match_count: int, device_name: str, pretrained: str):
    import cv2
    import kornia as K
    import numpy as np
    import torch
    from PIL import Image

    matcher, device = load_loftr(device_name, pretrained)
    left_rgb = Image.open(left_path).convert("RGB")
    right_rgb = Image.open(right_path).convert("RGB")
    left_bgr = cv2.cvtColor(np.array(left_rgb), cv2.COLOR_RGB2BGR)
    right_bgr = cv2.cvtColor(np.array(right_rgb), cv2.COLOR_RGB2BGR)

    scale = scale_percent / 100.0
    size = (max(1, int(left_bgr.shape[1] * scale)), max(1, int(left_bgr.shape[0] * scale)))
    left_small = cv2.resize(left_bgr, size, interpolation=cv2.INTER_AREA)
    right_small = cv2.resize(right_bgr, size, interpolation=cv2.INTER_AREA)

    left_gray = cv2.cvtColor(left_small, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_small, cv2.COLOR_BGR2GRAY)
    tensor_left = K.image_to_tensor(left_gray, keepdim=False).float().to(device) / 255.0
    tensor_right = K.image_to_tensor(right_gray, keepdim=False).float().to(device) / 255.0

    with torch.no_grad():
        correspondences = matcher({"image0": tensor_left, "image1": tensor_right})

    pts0 = correspondences["keypoints0"].cpu().numpy() / scale
    pts1 = correspondences["keypoints1"].cpu().numpy() / scale
    if len(pts0) < min_match_count:
        return pts0, pts1, None, None

    fundamental_matrix, mask = cv2.findFundamentalMat(
        pts0.reshape(-1, 1, 2).astype(np.float32),
        pts1.reshape(-1, 1, 2).astype(np.float32),
        cv2.FM_RANSAC,
        1.0,
        0.99,
    )
    inlier_mask = mask.ravel().astype(bool) if mask is not None else None
    return pts0, pts1, fundamental_matrix, inlier_mask


def save_visualization(output_path: Path, left_path: Path, right_path: Path, pts0, pts1, inlier_mask) -> None:
    import cv2

    left = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
    right = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
    if left is None or right is None:
        raise ValueError("Could not read images for visualization.")

    if inlier_mask is not None:
        pts0 = pts0[inlier_mask]
        pts1 = pts1[inlier_mask]
    keypoints_left = [cv2.KeyPoint(float(x), float(y), 1) for x, y in pts0]
    keypoints_right = [cv2.KeyPoint(float(x), float(y), 1) for x, y in pts1]
    matches = [cv2.DMatch(i, i, 0) for i in range(len(keypoints_left))]
    rendered = cv2.drawMatches(left, keypoints_left, right, keypoints_right, matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), rendered)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--scale-percent", type=float, default=50)
    parser.add_argument("--min-match-count", type=int, default=10)
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'.")
    parser.add_argument("--pretrained", default="outdoor", choices=["outdoor", "indoor"])
    parser.add_argument("--save-visualization", type=Path)
    args = parser.parse_args()

    pts0, pts1, _, inlier_mask = match_loftr(args.left, args.right, args.scale_percent, args.min_match_count, args.device, args.pretrained)
    inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    print(f"Initial matches: {len(pts0)}")
    print(f"RANSAC inliers: {inliers}")
    if args.save_visualization:
        save_visualization(args.save_visualization, args.left, args.right, pts0, pts1, inlier_mask)


if __name__ == "__main__":
    main()
