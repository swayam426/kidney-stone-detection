"""
Kidney Stone Complexity Index (KSCI) — novel quantitative metric.

Computes a composite complexity score from stone region features in CT images.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.measure import label, regionprops


@dataclass
class KSCIResult:
    score: float
    size_component: float
    shape_component: float
    density_component: float
    spatial_component: float
    stone_area_px: int
    circularity: float


def _extract_stone_mask(gray: np.ndarray, threshold: int | None = None) -> np.ndarray:
    """Binary mask for bright stone-like regions via Otsu threshold."""
    if threshold is None:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # Stones often appear as hyperdense; keep brighter connected components
    if np.mean(binary) > 127:
        binary = 255 - binary

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    return binary


def compute_ksci(
    image: np.ndarray,
    weights: tuple[float, float, float, float] = (0.35, 0.25, 0.20, 0.20),
) -> KSCIResult:
    """
    Compute Kidney Stone Complexity Index (0–100 scale).

    Parameters
    ----------
    image : np.ndarray
        Grayscale or BGR image (H, W) or (H, W, 3).
    weights : tuple
        (size, shape, density, spatial) weights — must sum to 1.0.
    """
    w1, w2, w3, w4 = weights

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape[:2]
    total_area = h * w

    mask = _extract_stone_mask(gray)
    labeled = label(mask)
    regions = regionprops(labeled)

    if not regions:
        return KSCIResult(0.0, 0.0, 0.0, 0.0, 0.0, 0, 1.0)

    # Largest connected component as stone proxy
    region = max(regions, key=lambda r: r.area)
    stone_area = int(region.area)
    perimeter = max(region.perimeter, 1e-6)
    circularity = (4 * np.pi * region.area) / (perimeter**2)
    circularity = float(np.clip(circularity, 0, 1))

    # Components normalized to [0, 1]
    s_norm = min(stone_area / (0.15 * total_area), 1.0)
    shape_comp = 1.0 - circularity

    coords = gray[mask > 0]
    d_var = float(np.std(coords) / 128.0) if coords.size else 0.0
    d_var = min(d_var, 1.0)

    cy, cx = region.centroid
    # Stones near image center (renal hilum proxy) score higher
    dist = np.sqrt((cx / w - 0.5) ** 2 + (cy / h - 0.5) ** 2)
    spatial = min(dist * 2, 1.0)

    raw = w1 * s_norm + w2 * shape_comp + w3 * d_var + w4 * spatial
    score = float(np.clip(raw * 100, 0, 100))

    return KSCIResult(
        score=score,
        size_component=s_norm,
        shape_component=shape_comp,
        density_component=d_var,
        spatial_component=spatial,
        stone_area_px=stone_area,
        circularity=circularity,
    )
