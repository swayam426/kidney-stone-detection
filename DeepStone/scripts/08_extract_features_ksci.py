#!/usr/bin/env python3
"""
Phase 6 + 7: Extract quantitative features and compute KSCI for every case in
the segmentation test split, then summarise.

By default it uses the ground-truth masks (works without any training). Pass
``--predicted`` to run the trained U-Net and score its predicted masks instead.

Outputs:
    outputs/statistics/ksci_report.csv    one row per case
    outputs/statistics/ksci_report.json   full per-stone detail + aggregates
    outputs/statistics/ksci_distribution.png
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deepstone.config import PROJECT_ROOT as ROOT, load_config
from deepstone.features import extract_features
from deepstone.ksci import compute_ksci
from deepstone.utils import ensure_dir, save_json


def resolve(rel: str) -> Path:
    return ROOT / rel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predicted", action="store_true",
                    help="Use trained U-Net predictions instead of ground-truth masks")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()

    cfg = load_config()
    stats_dir = ensure_dir(resolve(cfg["dataset"]["stats_dir"]))
    manifest_path = resolve(cfg["segmentation"]["processed_dir"]) / "manifest.json"
    if not manifest_path.exists():
        print("Run scripts/06_prepare_segmentation.py first.")
        raise SystemExit(1)
    manifest = json.loads(manifest_path.read_text())
    cases = manifest["splits"][args.split]

    pipeline = None
    if args.predicted:
        from deepstone.inference import DeepStonePipeline
        pipeline = DeepStonePipeline(cfg)
        pipeline.load_segmenter()
        if pipeline._seg is None:
            print("No segmentation checkpoint; run scripts/07_train_segmentation.py "
                  "or omit --predicted.")
            raise SystemExit(1)

    feat_cfg = cfg["features"]
    rows, detail = [], []

    for case in cases:
        img = cv2.imread(case["image"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if args.predicted:
            mask, _ = pipeline.segment(img)
        else:
            gt = cv2.imread(case["mask"], cv2.IMREAD_GRAYSCALE)
            mask = (gt > cfg["segmentation"]["mask_threshold"]).astype(np.uint8)

        m = extract_features(mask, img,
                             pixel_spacing_mm=feat_cfg["pixel_spacing_mm"],
                             slice_thickness_mm=feat_cfg["slice_thickness_mm"],
                             min_area_px=feat_cfg["min_stone_area_px"])
        k = compute_ksci(m, cfg["ksci"])
        rows.append({
            "case": Path(case["image"]).name,
            "stone_count": m.stone_count,
            "largest_diameter_mm": m.largest_diameter_mm,
            "total_area_mm2": m.total_area_mm2,
            "total_volume_mm3": m.total_volume_mm3,
            "ksci": k.score,
            "grade": k.grade,
        })
        detail.append({"case": Path(case["image"]).name,
                       "measurements": m.to_dict(), "ksci": k.to_dict()})

    # CSV
    csv_path = stats_dir / "ksci_report.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    scores = [r["ksci"] for r in rows]
    grades = {}
    for r in rows:
        grades[r["grade"]] = grades.get(r["grade"], 0) + 1
    summary = {"n_cases": len(rows),
               "source": "predicted" if args.predicted else "ground_truth",
               "ksci_mean": round(float(np.mean(scores)), 2) if scores else 0,
               "ksci_std": round(float(np.std(scores)), 2) if scores else 0,
               "grade_distribution": grades}
    save_json({"summary": summary, "cases": detail}, stats_dir / "ksci_report.json")
    _plot(scores, stats_dir / "ksci_distribution.png")

    print(f"Processed {len(rows)} cases ({summary['source']} masks)")
    print(f"KSCI mean={summary['ksci_mean']} std={summary['ksci_std']}")
    print(f"Grades: {grades}")
    print(f"CSV: {csv_path}")


def _plot(scores, path):
    if not scores:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scores, bins=20, color="#3b6", edgecolor="black")
    ax.set_title("KSCI distribution"); ax.set_xlabel("KSCI (0-100)"); ax.set_ylabel("cases")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


if __name__ == "__main__":
    main()
