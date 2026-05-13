# Stereo Image Matching Course Lab: Sparse, SGBM, LoFTR, and PSMNet

## Project Overview

This repository is a cleaned, code-only version of a computer vision course lab on stereo image matching. It compares classical sparse feature matching, deep sparse matching with LoFTR, dense stereo with OpenCV SGBM, a PSMNet-style deep stereo baseline, and disparity-map evaluation.

The repository does not include course datasets, generated outputs, virtual environments, model weights, or third-party source trees. Those assets must be prepared separately.

## Motivation

The lab was designed to connect several levels of stereo correspondence:

- local keypoint matching and geometric verification,
- learned image matching with LoFTR,
- dense disparity estimation with SGBM,
- learned dense stereo through a PSMNet-style baseline,
- quantitative comparison against ground-truth disparity.

## Methods

### Sparse Feature Matching

`src/sparse_matching.py` supports SIFT, AKAZE, and ORB. It detects keypoints, matches descriptors, estimates the fundamental matrix with RANSAC, and exports match statistics.

### RANSAC and Fundamental Matrix Estimation

Sparse correspondences are filtered by `cv2.findFundamentalMat(..., cv2.FM_RANSAC)`. The resulting inlier mask is used for reporting robust match counts and inlier ratios.

### Epipolar Error Evaluation

The sparse pipeline computes point-to-epipolar-line distances for inlier matches and reports mean and median epipolar error.

### LoFTR-Based Deep Matching

`src/deep_sparse_loftr.py` uses Kornia's LoFTR implementation. The script runs LoFTR on a stereo pair, rescales matches to the original image coordinates, and applies RANSAC verification.

### SGBM Dense Stereo

`src/dense_matching_sgbm.py` computes dense disparity using OpenCV `StereoSGBM`. It can save the raw `.npy` disparity array and an optional color preview.

### PSMNet-Style Deep Stereo Baseline

`src/dense_matching_dl_psmnet.py` is an integration wrapper for an external PSMNet checkout and an external checkpoint. The original PSMNet repository and weights are not included here.

### Disparity Evaluation

`src/disparity_evaluation.py` evaluates predicted disparity against 16-bit encoded ground-truth disparity maps. It reports MAE, valid-pixel count, and completeness after outlier filtering.

## Repository Structure

```text
stereo-matching-course-lab/
  README.md
  requirements.txt
  .gitignore
  src/
    sparse_matching.py
    deep_sparse_loftr.py
    dense_matching_sgbm.py
    dense_matching_sgbm_optimized.py
    dense_matching_dl_psmnet.py
    disparity_evaluation.py
  examples/
    README.md
  docs/
    method_notes.md
  tests/
    test_imports.py
```

## Installation

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

For Linux or macOS, activate the environment with `source .venv/bin/activate`.

## Usage

Run sparse matching on a directory of stereo-pair folders:

```bash
python src/sparse_matching.py --data-dir examples/sparse_pairs --output-dir outputs/sparse --save-visuals
```

Run LoFTR matching on one stereo pair:

```bash
python src/deep_sparse_loftr.py --left path/to/left.jpg --right path/to/right.jpg --scale-percent 50
```

Run basic SGBM:

```bash
python src/dense_matching_sgbm.py --left path/to/left.png --right path/to/right.png --output-npy outputs/sgbm.npy
```

Run optimized SGBM with optional ground-truth evaluation:

```bash
python src/dense_matching_sgbm_optimized.py --left path/to/left.png --right path/to/right.png --ground-truth path/to/disp.png
```

Evaluate a disparity file:

```bash
python src/disparity_evaluation.py --predicted outputs/sgbm.npy --ground-truth path/to/disp.png
```

Run the PSMNet-style wrapper with external assets:

```bash
python src/dense_matching_dl_psmnet.py ^
  --left path/to/left.png ^
  --right path/to/right.png ^
  --psmnet-root path/to/PSMNet-master ^
  --weights path/to/sceneflow_psmnet.pth
```

## Data Preparation

Prepare data outside the repository, or place small local-only samples under ignored directories such as `data/` or `examples/local_data/`.

For sparse matching, use pair folders containing `1` and `2` images:

```text
data/sparse/
  pair_01/
    1.jpg
    2.jpg
```

For dense stereo, provide rectified left/right images. For evaluation, provide a ground-truth disparity image encoded as `disparity * 256`, which is common for 16-bit disparity PNGs.

## External Models and Dependencies

LoFTR weights are downloaded or loaded by Kornia according to its model configuration. PSMNet is not vendored. To use `dense_matching_dl_psmnet.py`, prepare:

- an external PSMNet source checkout containing `models/stackhourglass.py`,
- an external checkpoint such as a Scene Flow pretrained `.pth` file,
- stereo input images prepared outside this repository.

## What I Implemented

- sparse feature matching experiments using SIFT, AKAZE, and ORB,
- RANSAC-based fundamental matrix estimation,
- epipolar error statistics for sparse matches,
- LoFTR-based deep matching workflow with RANSAC filtering,
- SGBM dense disparity estimation and parameter-tuned variant,
- PSMNet integration wrapper for external model code and weights,
- MAE and completeness evaluation for disparity maps.

## Excluded Files / Data Notice

The upload version intentionally excludes:

- `cv_gpu_env/`
- `PSMNet-master/`
- `sceneflow_psmnet.pth` and all model weights
- `data/`
- `outputs/`, `output/`, `outputs_deep/`
- `1/`
- course task files, PPTs, screenshots, reports, and generated images
- `.npy` result arrays and other large output files

This keeps the repository focused on original experiment code and avoids redistributing data, model checkpoints, third-party repositories, or course materials with unclear upload rights.

## Limitations

- LoFTR and PSMNet require large dependencies and model assets that are not included.
- SGBM expects rectified stereo pairs.
- The scripts are research/course-lab utilities rather than a packaged library.
- Evaluation assumes a common `disp * 256` ground-truth encoding unless changed by `--encoding-scale`.

## References / Acknowledgements

- OpenCV SIFT, AKAZE, ORB, RANSAC, and StereoSGBM APIs.
- Kornia LoFTR implementation.
- PSMNet: Jia-Ren Chang and Yong-Sheng Chen, "Pyramid Stereo Matching Network", CVPR 2018.
- The course lab that motivated the comparison across classical and deep stereo matching methods.
