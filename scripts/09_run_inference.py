#!/usr/bin/env python3
"""
Phase 8: Run the full DeepStone pipeline on a single CT image from the CLI and
write a JSON result plus a PDF report.

    python scripts/09_run_inference.py path/to/ct.png
    python scripts/09_run_inference.py path/to/ct.png --force-segment
"""

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deepstone.config import PROJECT_ROOT as ROOT, load_config
from deepstone.inference import DeepStonePipeline
from deepstone.report import generate_report
from deepstone.utils import ensure_dir, save_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="Path to a CT image (png/jpg/tif)")
    ap.add_argument("--force-segment", action="store_true",
                    help="Segment even if classified non-stone")
    ap.add_argument("--case-id", default=None)
    args = ap.parse_args()

    cfg = load_config()
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Cannot read image: {args.image}")
        raise SystemExit(1)

    pipeline = DeepStonePipeline(cfg)
    result = pipeline.run(img, force_segment=args.force_segment)

    report_dir = ensure_dir(ROOT / cfg["deployment"]["report_dir"])
    case_id = args.case_id or Path(args.image).stem

    save_json(result.to_dict(), report_dir / f"{case_id}_result.json")
    pdf_path = report_dir / f"{case_id}_report.pdf"
    generate_report(result.to_dict(), pdf_path,
                    overlay=result.overlay, ct_image=img, case_id=case_id)

    print(f"Label: {result.classification.get('label')}  "
          f"KSCI: {result.ksci.get('score')} ({result.ksci.get('grade')})")
    print(f"Report: {pdf_path}")
    print(f"JSON:   {report_dir / f'{case_id}_result.json'}")


if __name__ == "__main__":
    main()
