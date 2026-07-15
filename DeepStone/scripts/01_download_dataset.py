#!/usr/bin/env python3
"""
Phase 2 — Step 1: Download CT Kidney dataset from Kaggle.

Dataset: nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone
https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone

Requires Kaggle API credentials at ~/.kaggle/kaggle.json
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deepstone.config import load_config, get_path
from deepstone.utils import ensure_dir


def download_dataset() -> Path:
    cfg = load_config()
    slug = cfg["dataset"]["kaggle_slug"]
    raw_dir = ensure_dir(get_path("raw_dir", cfg))

    print(f"Downloading Kaggle dataset: {slug}")
    print(f"Destination: {raw_dir}")

    cmd = [
        sys.executable, "-m", "kaggle", "datasets", "download",
        "-d", slug,
        "-p", str(raw_dir),
        "--unzip",
    ]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print("\nERROR: Kaggle download failed.")
        print("Ensure you have:")
        print("  1. pip install kaggle")
        print("  2. API token at %USERPROFILE%\\.kaggle\\kaggle.json")
        print("  3. Accepted dataset terms on Kaggle website")
        raise SystemExit(1) from e

    print("Download complete.")
    return raw_dir


if __name__ == "__main__":
    download_dataset()
