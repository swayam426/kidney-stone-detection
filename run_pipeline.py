#!/usr/bin/env python3
"""Run DeepStone Phases 2–3 pipeline end-to-end."""

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "01_download_dataset.py",
    "02_prepare_dataset.py",
    "03_preprocess_images.py",
]


def main() -> None:
    root = Path(__file__).resolve().parent
    for script in SCRIPTS:
        path = root / "scripts" / script
        print(f"\n{'='*60}\nRunning {script}\n{'='*60}")
        result = subprocess.run([sys.executable, str(path)])
        if result.returncode != 0:
            print(f"\nPipeline stopped at {script}")
            sys.exit(result.returncode)
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
