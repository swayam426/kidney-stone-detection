"""Image preprocessing and augmentation for DeepStone."""

import cv2
import numpy as np
from skimage import exposure


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_image(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def normalize_pixels(image: np.ndarray, pixel_range: tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    img = image.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    lo, hi = pixel_range
    return np.clip(img, lo, hi)


def denoise_image(image: np.ndarray, method: str = "gaussian") -> np.ndarray:
    if method == "bilateral":
        return cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
    return cv2.GaussianBlur(image, (5, 5), 0)


def enhance_contrast(image: np.ndarray, method: str = "clahe") -> np.ndarray:
    if image.dtype != np.uint8:
        img = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    else:
        img = image

    if method == "clahe":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(img)

    return exposure.equalize_hist(img).astype(np.uint8) * 255 if img.max() <= 1 else exposure.equalize_adapthist(img)


def preprocess_image(
    image: np.ndarray,
    target_size: tuple[int, int] = (512, 512),
    denoise: bool = True,
    enhance: bool = True,
    normalize: bool = True,
    pixel_range: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Full preprocessing pipeline for a single image."""
    gray = to_grayscale(image)
    gray = resize_image(gray, target_size)

    if denoise:
        gray = denoise_image(gray)

    if enhance:
        gray = enhance_contrast(gray, method="clahe")

    if normalize:
        return normalize_pixels(gray, pixel_range)

    return gray


def build_augmentation_pipeline(cfg: dict):
    """Build Albumentations augmentation pipeline from config."""
    import albumentations as A

    aug_cfg = cfg.get("augmentation", {})
    if not aug_cfg.get("enabled", True):
        return None

    return A.Compose(
        [
            A.Rotate(limit=aug_cfg.get("rotation_limit", 25), p=0.7),
            A.HorizontalFlip(p=0.5 if aug_cfg.get("horizontal_flip", True) else 0.0),
            A.VerticalFlip(p=0.3 if aug_cfg.get("vertical_flip", True) else 0.0),
            A.RandomBrightnessContrast(
                brightness_limit=aug_cfg.get("brightness_limit", 0.2),
                contrast_limit=0.1,
                p=0.6,
            ),
            A.Affine(
                scale=(1.0 - aug_cfg.get("zoom_limit", 0.15), 1.0 + aug_cfg.get("zoom_limit", 0.15)),
                p=0.5,
            ),
        ]
    )
