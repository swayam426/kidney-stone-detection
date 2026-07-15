#!/usr/bin/env python3
"""
Phase 5 — Step 1: Prepare the stone-segmentation dataset.

Consumes a dataset laid out as:

    <source_dir>/
        image/   1.tif, 10.tif, ...
        label/   1.tif, 10.tif, ...   (annotation masks; non-zero = stone)

(This matches the uploaded stone-mask archive.) It pairs images with masks by
filename stem, verifies both are readable, and writes a manifest with a
train/val/test split (reusing config.split ratios & seed). No pixels are moved;
the manifest stores absolute paths, keeping the step fast and lossless.
"""

import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deepstone.config import PROJECT_ROOT as ROOT, load_config
from deepstone.utils import ensure_dir, is_valid_image, save_json

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def resolve(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else ROOT / rel


def find_pairs(image_dir: Path, label_dir: Path):
    labels = {}
    for p in label_dir.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS:
            labels[p.stem] = p
    pairs, missing = [], 0
    for img in sorted(image_dir.rglob("*")):
        if img.suffix.lower() not in IMAGE_EXTS:
            continue
        mask = labels.get(img.stem)
        if mask is None:
            missing += 1
            continue
        pairs.append((img, mask))
    return pairs, missing


def main() -> None:
    cfg = load_config()
    s = cfg["segmentation"]
    split_cfg = cfg["split"]

    source = resolve(s["source_dir"])
    image_dir = source / s["image_subdir"]
    label_dir = source / s["label_subdir"]
    out_dir = ensure_dir(resolve(s["processed_dir"]))
    stats_dir = ensure_dir(resolve(cfg["dataset"]["stats_dir"]))

    if not image_dir.exists() or not label_dir.exists():
        print(f"Expected image/ and label/ under {source}")
        print("Extract the stone-mask archive there, e.g.:")
        print(f"  unzip archive.zip -d {source.parent}  (so you get {source}/image, {source}/label)")
        raise SystemExit(1)

    pairs, missing = find_pairs(image_dir, label_dir)
    print(f"Found {len(pairs)} image/mask pairs ({missing} images had no matching mask)")
    if not pairs:
        raise SystemExit(1)

    # Validate a light sample for readability
    for img, mask in pairs[:20]:
        if not (is_valid_image(img) and is_valid_image(mask)):
            print(f"Warning: unreadable pair {img} / {mask}")

    seed = split_cfg["random_seed"]
    train, temp = train_test_split(pairs, test_size=1 - split_cfg["train_ratio"],
                                   random_state=seed)
    val_ratio_adj = split_cfg["val_ratio"] / (split_cfg["val_ratio"] + split_cfg["test_ratio"])
    val, test = train_test_split(temp, test_size=1 - val_ratio_adj, random_state=seed)

    manifest = {
        "source_dir": str(source),
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "splits": {
            name: [{"image": str(i), "mask": str(m)} for i, m in split]
            for name, split in {"train": train, "val": val, "test": test}.items()
        },
    }
    manifest_path = out_dir / "manifest.json"
    save_json(manifest, manifest_path)
    save_json(manifest["counts"], stats_dir / "segmentation_split_counts.json")

    print(f"Manifest written: {manifest_path}")
    print(f"  train={len(train)} val={len(val)} test={len(test)}")


if __name__ == "__main__":
    main()
