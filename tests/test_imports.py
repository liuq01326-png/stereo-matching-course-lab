import importlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))


def test_modules_import_without_data_or_weights():
    modules = [
        "sparse_matching",
        "deep_sparse_loftr",
        "dense_matching_sgbm",
        "dense_matching_sgbm_optimized",
        "dense_matching_dl_psmnet",
        "disparity_evaluation",
    ]
    for module in modules:
        importlib.import_module(module)
