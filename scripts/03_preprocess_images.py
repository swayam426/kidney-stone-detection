#!/usr/bin/env python3
"""
Phase 3: Image preprocessing and augmentation.

- Resize to 512×512
- Normalize pixel values
- Denoise and contrast enhancement
- Augmentation for training set (rotation, flip, brightness, zoom)
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deepstone.config import load_config, get_path
from deepstone.ksci import compute_ksci
from deepstone.preprocessing import build_augmentation_pipeline, preprocess_image
from deepstone.utils import ensure_dir, save_json


def process_split(
    src_split_dir: Path,
    dst_split_dir: Path,
    cfg: dict,
    augment: bool = False,
) -> dict:
    prep_cfg = cfg["preprocessing"]
    target_size = tuple(prep_cfg["target_size"])
    pixel_range = tuple(prep_cfg["pixel_range"])
    aug_pipeline = build_augmentation_pipeline(cfg) if augment else None
    aug_per = cfg["augmentation"].get("augment_per_train_image", 2)

    stats = {"processed": 0, "augmented": 0, "ksci_scores": []}

    for class_dir in sorted(src_split_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        out_class = ensure_dir(dst_split_dir / class_dir.name)

        for img_path in tqdm(list(class_dir.glob("*")), desc=f"{src_split_dir.name}/{class_dir.name}"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            processed = preprocess_image(
                img,
                target_size=target_size,
                denoise=prep_cfg.get("denoise", True),
                enhance=prep_cfg.get("enhance_contrast", True),
                normalize=prep_cfg.get("normalize", True),
                pixel_range=pixel_range,
            )

            out_name = img_path.stem + ".png"
            if processed.dtype != np.uint8:
                save_img = (processed * 255).astype(np.uint8)
            else:
                save_img = processed
            cv2.imwrite(str(out_class / out_name), save_img)
            stats["processed"] += 1

            if class_dir.name == "stone":
                ksci = compute_ksci(save_img, weights=(
                    cfg["ksci"]["size_weight"],
                    cfg["ksci"]["shape_weight"],
                    cfg["ksci"]["density_weight"],
                    cfg["ksci"]["spatial_weight"],
                ))
                stats["ksci_scores"].append({
                    "file": out_name,
                    "ksci": round(ksci.score, 2),
                    "circularity": round(ksci.circularity, 3),
                })

            if augment and aug_pipeline:
                for j in range(aug_per):
                    aug = aug_pipeline(image=save_img)["image"]
                    aug_name = f"{img_path.stem}_aug{j}.png"
                    cv2.imwrite(str(out_class / aug_name), aug)
                    stats["augmented"] += 1

    return stats


def main() -> None:
    cfg = load_config()
    processed_dir = get_path("processed_dir", cfg)
    preprocessed_dir = ensure_dir(get_path("preprocessed_dir", cfg))
    stats_dir = ensure_dir(get_path("stats_dir", cfg))

    if not processed_dir.exists():
        print("Processed data not found. Run: python scripts/02_prepare_dataset.py")
        raise SystemExit(1)

    all_stats = {}

    for split in ["train", "val", "test"]:
        src = processed_dir / split
        if not src.exists():
            continue
        dst = preprocessed_dir / split
        augment = split == "train"
        all_stats[split] = process_split(src, dst, cfg, augment=augment)

    save_json(all_stats, stats_dir / "preprocessing_stats.json")
    print(f"\nPreprocessed dataset: {preprocessed_dir}")
    for split, s in all_stats.items():
        print(f"  {split}: {s['processed']} processed, {s.get('augmented', 0)} augmented")


if __name__ == "__main__":
    main()
