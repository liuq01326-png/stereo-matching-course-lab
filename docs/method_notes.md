# Method Notes

## Sparse Matching

The sparse pipeline compares hand-crafted local feature families:

- SIFT with FLANN matching and Lowe ratio filtering,
- AKAZE with binary descriptors and cross-checked Hamming matching,
- ORB with binary descriptors and cross-checked Hamming matching.

After descriptor matching, correspondences are converted into point coordinates and passed to RANSAC-based fundamental matrix estimation.

## Epipolar Verification

The fundamental matrix maps a point in one image to an epipolar line in the other image. The project reports the distance from each inlier point to its corresponding epipolar line as a geometric quality metric.

## LoFTR

LoFTR is used as a deep sparse or semi-dense matching baseline through Kornia. It does not require a hand-crafted detector/descriptor stage. The upload version initializes LoFTR only when the script is executed, so import checks do not download or load model weights.

## SGBM

Semi-Global Block Matching estimates a dense disparity map for rectified stereo images. The basic script exposes common parameters such as block size and disparity range. The optimized script adds image resizing and optional evaluation against ground truth.

## PSMNet-Style Baseline

PSMNet is treated as an external dependency. The wrapper shows how the lab integrated a pretrained deep stereo model while keeping the third-party repository and checkpoint outside this repository.

## Evaluation

The evaluation script loads `.npy` predictions or image-based disparity maps, resizes prediction and ground truth when needed, masks invalid ground-truth pixels, filters large outliers, and reports MAE plus completeness.
