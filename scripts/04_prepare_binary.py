#!/usr/bin/env python3
"""
Phase 4 — Step 1: Build the binary (Stone vs Non-Stone) dataset.

Re-maps the four-class processed dataset into two classes:

    normal ┐
    cyst   ├─► non_stone
    tumor  ┘
    stone  ─► stone

Reads the split produced by scripts/02_prepare_dataset.py
(data/processed/{train,val,test}/{normal,cyst,tumor,stone}) and writes a
mirrored two-class tree to config.classification.binary_processed_dir.

This preserves the original train/val/test split so results stay comparable.
"""

import shutil
import sys
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deepstone.config import PROJECT_ROOT as ROOT, load_config
from deepstone.utils import ensure_dir, save_json


def resolve(rel: str) -> Path:
    return ROOT / rel


def remap_label(source_label: str, non_stone_sources: set[str], stone_class: str) -> str | None:
    label = source_label.strip().lower()
    if label == stone_class:
        return "stone"
    if label in non_stone_sources:
        return "non_stone"
    return None


def main() -> None:
    cfg = load_config()
    cls_cfg = cfg["classification"]

    processed_dir = resolve(cfg["dataset"]["processed_dir"])
    out_dir = ensure_dir(resolve(cls_cfg["binary_processed_dir"]))
    stats_dir = ensure_dir(resolve(cfg["dataset"]["stats_dir"]))

    if not processed_dir.exists():
        print("Four-class processed data not found.")
        print("Run: python scripts/02_prepare_dataset.py first.")
        raise SystemExit(1)

    non_stone_sources = {s.lower() for s in cls_cfg["non_stone_source"]}
    stone_class = cfg["dataset"]["stone_focus_class"].lower()

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for split in ["train", "val", "test"]:
        split_dir = processed_dir / split
        if not split_dir.exists():
            continue
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            target = remap_label(class_dir.name, non_stone_sources, stone_class)
            if target is None:
                continue
            dst_class = ensure_dir(out_dir / split / target)
            images = [p for p in class_dir.glob("*") if p.is_file()]
            for img in tqdm(images, desc=f"{split}: {class_dir.name} -> {target}"):
                # Prefix with source class to avoid filename collisions in merged folder
                dst = dst_class / f"{class_dir.name}__{img.name}"
                shutil.copy2(img, dst)
                counts[split][target] += 1

    counts = {k: dict(v) for k, v in counts.items()}
    save_json(counts, stats_dir / "binary_split_counts.json")

    print(f"\nBinary dataset written to: {out_dir}")
    for split, c in counts.items():
        total = sum(c.values())
        print(f"  {split}: {total} images — {c}")

    if not counts:
        print("\nNo images were remapped. Check that the processed folders "
              "contain normal/cyst/tumor/stone subfolders.")


if __name__ == "__main__":
    main()
