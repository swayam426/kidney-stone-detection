#!/usr/bin/env python3
"""
Phase 2 — Step 2: Prepare and split dataset.

- Parse kidneyData.csv labels
- Remove corrupted/duplicate images
- Standardize to PNG format
- Stratified train/val/test split
- Generate statistics report
"""

import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
from sklearn.model_selection import train_test_split
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deepstone.config import load_config, get_path
from deepstone.statistics import compute_class_counts, generate_statistics_report
from deepstone.utils import ensure_dir, file_hash, is_valid_image, normalize_class_name, save_json

def find_csv_and_images(raw_dir: Path):

    csv_path = None

    for p in raw_dir.rglob("kidneyData.csv"):
        csv_path = p
        break

    image_root = raw_dir

    classes = {"Normal", "Stone", "Tumor", "Cyst"}

    # If raw already contains class folders
    if classes.issubset({d.name for d in raw_dir.iterdir() if d.is_dir()}):
        return csv_path, raw_dir

    # Otherwise search recursively
    for d in raw_dir.rglob("*"):

        if d.is_dir():

            names = {x.name for x in d.iterdir() if x.is_dir()}

            if classes.issubset(names):
                image_root = d
                break

    return csv_path, image_root

def load_records(csv_path: Path | None, image_root: Path) -> list[dict]:
    """
    Load dataset records from kidneyData.csv.

    Supports the Kaggle CT Kidney Dataset:
    Columns:
        image_id
        path
        diag
        Class
    """

    records = []

    if csv_path and csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            for row in reader:

                # Get label from available columns
                label = (
                    row.get("Class")
                    or row.get("diag")
                    or row.get("class")
                    or row.get("diagnosis")
                    or ""
                )

                label = normalize_class_name(label)

                rel_path = row.get("path", "").strip()

                if not rel_path:
                    continue

                # Example:
                # /content/data/CT KIDNEY DATASET Normal, CYST, TUMOR and STONE/TUMOR/Tumor-(1044).jpg

                image_name = Path(rel_path).name

                class_folder = label

                img_path = image_root / class_folder / image_name

                if img_path.exists():
                    records.append(
                        {
                            "path": img_path,
                            "label": label,
                        }
                    )

    else:
        # Folder based loading
        for class_dir in image_root.iterdir():

            if not class_dir.is_dir():
                continue

            label = normalize_class_name(class_dir.name)

            for img in class_dir.rglob("*"):

                if img.suffix.lower() in {
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".bmp",
                    ".tif",
                    ".tiff",
                }:

                    records.append(
                        {
                            "path": img,
                            "label": label,
                        }
                    )

    return records
def deduplicate_records(records: list[dict]) -> tuple[list[dict], int, int]:
    seen_hashes: set[str] = set()
    clean = []
    dup_count = 0
    corrupt_count = 0

    for rec in tqdm(records, desc="Validating images"):
        path = rec["path"]
        if not is_valid_image(path):
            corrupt_count += 1
            continue
        h = file_hash(path)
        if h in seen_hashes:
            dup_count += 1
            continue
        seen_hashes.add(h)
        clean.append({**rec, "hash": h})

    return clean, dup_count, corrupt_count


def save_as_png(src: Path, dst: Path) -> None:
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), img)


def split_and_copy(records: list[dict], cfg: dict) -> dict:
    processed_dir = ensure_dir(get_path("processed_dir", cfg))
    split_cfg = cfg["split"]

    labels = [r["label"] for r in records]
    train_r, temp_r = train_test_split(
        records,
        test_size=1 - split_cfg["train_ratio"],
        random_state=split_cfg["random_seed"],
        stratify=labels if split_cfg.get("stratify") else None,
    )
    val_ratio_adj = split_cfg["val_ratio"] / (split_cfg["val_ratio"] + split_cfg["test_ratio"])
    temp_labels = [r["label"] for r in temp_r]
    val_r, test_r = train_test_split(
        temp_r,
        test_size=1 - val_ratio_adj,
        random_state=split_cfg["random_seed"],
        stratify=temp_labels if split_cfg.get("stratify") else None,
    )

    splits = {"train": train_r, "val": val_r, "test": test_r}
    split_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for split_name, split_records in splits.items():
        for i, rec in enumerate(tqdm(split_records, desc=f"Copying {split_name}")):
            label = rec["label"]
            dst = processed_dir / split_name / label / f"{rec['hash'][:12]}_{i:05d}.png"
            save_as_png(rec["path"], dst)
            split_counts[split_name][label] += 1

    return {k: dict(v) for k, v in split_counts.items()}


def main() -> None:
    cfg = load_config()
    raw_dir = get_path("raw_dir", cfg)
    stats_dir = ensure_dir(get_path("stats_dir", cfg))

    if not raw_dir.exists() or not any(raw_dir.iterdir()):
        print("Raw data not found. Run: python scripts/01_download_dataset.py")
        raise SystemExit(1)

    csv_path, image_root = find_csv_and_images(raw_dir)
    print(f"CSV: {csv_path}")
    print(f"Images: {image_root}")

    records = load_records(csv_path, image_root)
    print(f"Found {len(records)} records")

    clean, dups, corrupt = deduplicate_records(records)
    print(f"After cleaning: {len(clean)} (removed {dups} duplicates, {corrupt} corrupt)")

    split_counts = split_and_copy(clean, cfg)

    report_path = generate_statistics_report(
        split_counts,
        stats_dir,
        extra={
            "source": cfg["dataset"]["kaggle_slug"],
            "total_clean": len(clean),
            "duplicates_removed": dups,
            "corrupt_removed": corrupt,
        },
    )

    save_json(split_counts, stats_dir / "split_counts.json")
    print(f"\nDataset prepared at: {get_path('processed_dir', cfg)}")
    print(f"Statistics: {report_path}")

    for split, counts in split_counts.items():
        print(f"  {split}: {sum(counts.values())} images — {counts}")


if __name__ == "__main__":
    main()
