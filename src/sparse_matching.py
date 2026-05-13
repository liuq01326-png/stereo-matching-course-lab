"""Sparse feature matching with RANSAC-based epipolar verification.

Expected input layout:
    data/sparse/
      pair_01/1.jpg
      pair_01/2.jpg

The script supports SIFT, AKAZE, and ORB. It writes a CSV summary and optional
match visualizations to an output directory supplied on the command line.
"""

from __future__ import annotations

import argparse
from pathlib import Path


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def load_pair(pair_dir: Path):
    import cv2

    paths = []
    for stem in ("1", "2"):
        match = next((pair_dir / f"{stem}{ext}" for ext in IMAGE_EXTENSIONS if (pair_dir / f"{stem}{ext}").exists()), None)
        if match is None:
            raise FileNotFoundError(f"Could not find {stem} image in {pair_dir}")
        paths.append(match)

    left_color = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
    right_color = cv2.imread(str(paths[1]), cv2.IMREAD_COLOR)
    if left_color is None or right_color is None:
        raise ValueError(f"OpenCV failed to read image pair in {pair_dir}")

    left_gray = cv2.cvtColor(left_color, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_color, cv2.COLOR_BGR2GRAY)
    return left_gray, right_gray, left_color, right_color


def get_matches_and_keypoints(img1_gray, img2_gray, method: str, max_matches: int):
    import cv2

    if method == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise RuntimeError("SIFT is not available in this OpenCV build.")
        detector = cv2.SIFT_create()
        kp1, des1 = detector.detectAndCompute(img1_gray, None)
        kp2, des2 = detector.detectAndCompute(img2_gray, None)
        if des1 is None or des2 is None:
            return kp1, kp2, []
        matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
        good = []
        for pair in matcher.knnMatch(des1, des2, k=2):
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    good.append(m)
        return kp1, kp2, sorted(good, key=lambda m: m.distance)[:max_matches]

    if method == "akaze":
        detector = cv2.AKAZE_create()
        norm = cv2.NORM_HAMMING
    elif method == "orb":
        detector = cv2.ORB_create(2000)
        norm = cv2.NORM_HAMMING
    else:
        raise ValueError(f"Unknown method: {method}")

    kp1, des1 = detector.detectAndCompute(img1_gray, None)
    kp2, des2 = detector.detectAndCompute(img2_gray, None)
    if des1 is None or des2 is None:
        return kp1, kp2, []
    matcher = cv2.BFMatcher(norm, crossCheck=True)
    matches = matcher.match(des1, des2)
    return kp1, kp2, sorted(matches, key=lambda m: m.distance)[:max_matches]


def matches_to_points(kp1, kp2, matches):
    import numpy as np

    if not matches:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    return pts1, pts2


def estimate_fundamental_matrix(pts1, pts2, ransac_threshold: float):
    import cv2

    if pts1.shape[0] < 8:
        return None, None
    matrix, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, ransac_threshold, 0.99)
    if mask is None:
        return matrix, None
    return matrix, mask.ravel().astype(bool)


def epipolar_errors(fundamental_matrix, pts1, pts2):
    import numpy as np

    if fundamental_matrix is None or pts1.shape[0] == 0:
        return np.array([], dtype=np.float32)
    ones = np.ones((pts1.shape[0], 1), dtype=np.float32)
    x1h = np.hstack([pts1, ones])
    x2h = np.hstack([pts2, ones])
    lines2 = (fundamental_matrix @ x1h.T).T
    numerator = np.abs(np.sum(x2h * lines2, axis=1))
    denominator = np.sqrt(lines2[:, 0] ** 2 + lines2[:, 1] ** 2) + 1e-12
    return numerator / denominator


def draw_matches(output_dir: Path, pair_name: str, method: str, left_color, right_color, kp1, kp2, matches, inlier_mask):
    import cv2

    if not matches:
        return
    all_path = output_dir / f"{pair_name}_{method}_all.png"
    all_image = cv2.drawMatches(left_color, kp1, right_color, kp2, matches, None, flags=2)
    cv2.imwrite(str(all_path), all_image)

    if inlier_mask is not None:
        inlier_matches = [m for m, keep in zip(matches, inlier_mask) if keep]
        inlier_path = output_dir / f"{pair_name}_{method}_inliers.png"
        inlier_image = cv2.drawMatches(left_color, kp1, right_color, kp2, inlier_matches, None, flags=2)
        cv2.imwrite(str(inlier_path), inlier_image)


def process_pair(pair_dir: Path, methods: list[str], max_matches: int, ransac_threshold: float, output_dir: Path, save_visuals: bool):
    import numpy as np

    left_gray, right_gray, left_color, right_color = load_pair(pair_dir)
    rows = []
    for method in methods:
        kp1, kp2, matches = get_matches_and_keypoints(left_gray, right_gray, method, max_matches)
        pts1, pts2 = matches_to_points(kp1, kp2, matches)
        matrix, mask = estimate_fundamental_matrix(pts1, pts2, ransac_threshold)
        errors = epipolar_errors(matrix, pts1, pts2)
        inlier_errors = errors[mask] if mask is not None and errors.size else np.array([])
        num_inliers = int(mask.sum()) if mask is not None else 0
        rows.append(
            {
                "pair": pair_dir.name,
                "method": method,
                "num_matches": len(matches),
                "num_inliers": num_inliers,
                "inlier_ratio": num_inliers / max(1, len(matches)),
                "mean_epi_err": float(np.mean(inlier_errors)) if inlier_errors.size else np.nan,
                "median_epi_err": float(np.median(inlier_errors)) if inlier_errors.size else np.nan,
            }
        )
        if save_visuals:
            draw_matches(output_dir, pair_dir.name, method, left_color, right_color, kp1, kp2, matches, mask)
    return rows


def main() -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing pair subfolders.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sparse"), help="Directory for CSV and optional visualizations.")
    parser.add_argument("--methods", nargs="+", default=["sift", "akaze", "orb"], choices=["sift", "akaze", "orb"])
    parser.add_argument("--max-matches", type=int, default=500)
    parser.add_argument("--ransac-threshold", type=float, default=3.0)
    parser.add_argument("--save-visuals", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for pair_dir in sorted(p for p in args.data_dir.iterdir() if p.is_dir()):
        rows.extend(process_pair(pair_dir, args.methods, args.max_matches, args.ransac_threshold, args.output_dir, args.save_visuals))

    output_csv = args.output_dir / "sparse_matching_results.csv"
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"Saved {len(rows)} rows to {output_csv}")


if __name__ == "__main__":
    main()
