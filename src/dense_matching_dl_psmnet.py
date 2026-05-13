"""PSMNet-style deep stereo baseline.

This script intentionally does not vendor PSMNet or any checkpoint. Pass the
path to a local PSMNet checkout and a local weight file when running it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def load_psmnet(psmnet_root: Path, weights_path: Path, max_disp: int, device_name: str):
    import torch

    model_dir = psmnet_root / "models"
    sys.path.insert(0, str(psmnet_root))
    sys.path.insert(0, str(model_dir))
    from stackhourglass import PSMNet  # type: ignore

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    model = PSMNet(max_disp).to(device).eval()
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    return model, device


def run_psmnet(left_path: Path, right_path: Path, psmnet_root: Path, weights_path: Path, scale_percent: float, max_disp: int, device_name: str):
    import numpy as np
    import torch
    import torchvision.transforms.functional as F
    from PIL import Image

    model, device = load_psmnet(psmnet_root, weights_path, max_disp, device_name)
    left = Image.open(left_path).convert("RGB")
    right = Image.open(right_path).convert("RGB")
    width = max(16, int(left.width * scale_percent / 100) // 16 * 16)
    height = max(16, int(left.height * scale_percent / 100) // 16 * 16)
    left = left.resize((width, height), Image.Resampling.BILINEAR)
    right = right.resize((width, height), Image.Resampling.BILINEAR)
    tensor_left = F.to_tensor(left).float().unsqueeze(0).to(device)
    tensor_right = F.to_tensor(right).float().unsqueeze(0).to(device)

    with torch.no_grad():
        disparity = model(tensor_left, tensor_right)
    return np.squeeze(disparity.detach().cpu().numpy())


def main() -> None:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--psmnet-root", type=Path, required=True, help="External PSMNet checkout containing models/stackhourglass.py.")
    parser.add_argument("--weights", type=Path, required=True, help="External PSMNet checkpoint, not stored in this repository.")
    parser.add_argument("--output-npy", type=Path, default=Path("outputs/psmnet_disparity.npy"))
    parser.add_argument("--scale-percent", type=float, default=50)
    parser.add_argument("--max-disp", type=int, default=192)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    disparity = run_psmnet(args.left, args.right, args.psmnet_root, args.weights, args.scale_percent, args.max_disp, args.device)
    args.output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_npy, disparity)
    print(f"Saved PSMNet disparity array to {args.output_npy}")


if __name__ == "__main__":
    main()
