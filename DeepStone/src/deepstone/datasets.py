"""PyTorch datasets for DeepStone (classification + segmentation)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except Exception:  # torch is optional at import time (e.g. for docs/tests)
    torch = None
    Dataset = object  # type: ignore


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
class ClassificationDataset(Dataset):
    """Folder-based image classification dataset (ImageFolder-style).

    Expects ``root/<class_name>/*.png``. Grayscale CT images are replicated
    to 3 channels so ImageNet-pretrained backbones can be used.
    """

    def __init__(self, root: str | Path, class_names: list[str], input_size=(224, 224),
                 train: bool = False):
        self.root = Path(root)
        self.class_names = list(class_names)
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.input_size = tuple(input_size)
        self.train = train
        self.samples: list[tuple[Path, int]] = []
        for cls in self.class_names:
            cdir = self.root / cls
            if not cdir.exists():
                continue
            for p in sorted(cdir.rglob("*")):
                if p.suffix.lower() in IMAGE_EXTS:
                    self.samples.append((p, self.class_to_idx[cls]))
        if not self.samples:
            raise RuntimeError(f"No images found under {self.root} for classes {self.class_names}")

    def __len__(self) -> int:
        return len(self.samples)

    def _load(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Cannot read {path}")
        img = cv2.resize(img, self.input_size, interpolation=cv2.INTER_AREA)
        return img

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = self._load(path).astype(np.float32) / 255.0
        if self.train:
            img = _light_augment(img)
        # ImageNet normalisation on a 3-channel replica
        img = np.stack([img, img, img], axis=0)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        img = (img - mean) / std
        return torch.from_numpy(img), int(label)

    def class_counts(self) -> dict[str, int]:
        counts = {c: 0 for c in self.class_names}
        for _, label in self.samples:
            counts[self.class_names[label]] += 1
        return counts


def _light_augment(img: np.ndarray) -> np.ndarray:
    if np.random.rand() < 0.5:
        img = img[:, ::-1].copy()
    if np.random.rand() < 0.3:
        k = np.random.choice([1, 3])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if np.random.rand() < 0.5:
        gamma = np.random.uniform(0.8, 1.2)
        img = np.clip(img ** gamma, 0, 1)
    return img


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
class SegmentationDataset(Dataset):
    """Image/mask segmentation dataset.

    ``pairs`` is a list of ``(image_path, mask_path)``. Masks are binarised:
    any pixel > ``mask_threshold`` becomes foreground (stone = 1).
    """

    def __init__(self, pairs: list[tuple[Path, Path]], input_size=(256, 256),
                 mask_threshold: int = 0, train: bool = False):
        self.pairs = list(pairs)
        self.input_size = tuple(input_size)
        self.mask_threshold = mask_threshold
        self.train = train

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.pairs[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            raise ValueError(f"Cannot read pair: {img_path} / {mask_path}")

        img = cv2.resize(img, self.input_size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, self.input_size, interpolation=cv2.INTER_NEAREST)
        binmask = (mask > self.mask_threshold).astype(np.float32)

        if self.train:
            if np.random.rand() < 0.5:
                img = img[:, ::-1].copy()
                binmask = binmask[:, ::-1].copy()
            if np.random.rand() < 0.5:
                img = img[::-1, :].copy()
                binmask = binmask[::-1, :].copy()

        img = img.astype(np.float32) / 255.0
        img = img[None, :, :]                 # (1, H, W)
        binmask = binmask[None, :, :]         # (1, H, W)
        return torch.from_numpy(img), torch.from_numpy(binmask)
