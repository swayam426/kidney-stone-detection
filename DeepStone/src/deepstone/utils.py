"""Utility functions for DeepStone pipeline."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".nii", ".nii.gz"}


def file_hash(path: Path, block_size: int = 65536) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(block_size):
            h.update(chunk)
    return h.hexdigest()


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        return arr is not None and arr.size > 0
    except Exception:
        return False


def normalize_class_name(label: str) -> str:
    label = label.strip().lower()
    mapping = {
        "tumour": "tumor",
        "tumor": "tumor",
        "normal": "normal",
        "cyst": "cyst",
        "stone": "stone",
    }
    return mapping.get(label, label)


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
