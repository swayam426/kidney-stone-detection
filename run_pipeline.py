#!/usr/bin/env python3
"""Run the DeepStone pipeline end-to-end.

Stages (skip any that don't apply with --from / --only):
    Phase 2-3  data prep + preprocessing (4-class)
    Phase 4    binary remap + classifier training
    Phase 5    segmentation prep + U-Net training
    Phase 6-7  feature extraction + KSCI report

Segmentation stages require the stone-mask dataset extracted to
config.segmentation.source_dir (image/ + label/). Training stages need
torch installed and, ideally, a GPU.
"""

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "01_download_dataset.py",
    "02_prepare_dataset.py",
    "03_preprocess_images.py",
    "04_prepare_binary.py",
    "05_train_classifier.py",
    "06_prepare_segmentation.py",
    "07_train_segmentation.py",
    "08_extract_features_ksci.py",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default=None,
                    help="Script name (or number, e.g. 04) to start from")
    ap.add_argument("--only", nargs="*", default=None,
                    help="Run only these script numbers, e.g. --only 04 05")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    scripts = SCRIPTS
    if args.only:
        scripts = [s for s in SCRIPTS if s[:2] in args.only]
    elif args.start:
        key = args.start[:2]
        idx = next((i for i, s in enumerate(SCRIPTS) if s[:2] == key), 0)
        scripts = SCRIPTS[idx:]

    for script in scripts:
        path = root / "scripts" / script
        print(f"\n{'='*60}\nRunning {script}\n{'='*60}")
        result = subprocess.run([sys.executable, str(path)])
        if result.returncode != 0:
            print(f"\nPipeline stopped at {script}")
            sys.exit(result.returncode)
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
