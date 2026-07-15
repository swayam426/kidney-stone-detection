"""
Phase 6 — Quantitative feature extraction from a stone segmentation mask.

Given a binary mask (stone = foreground) and the CT image, extract per-stone
and aggregate measurements using OpenCV / scikit-image:

    - area (px and mm^2)
    - max diameter / equivalent diameter (px and mm)
    - bounding box
    - centroid + normalised location (and a coarse anatomical zone)
    - estimated volume (single-slice, mm^3)
    - shape descriptors (circularity, solidity, eccentricity)
    - optional mean HU-proxy intensity from the CT image
    - stone count
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import cv2
import numpy as np
from skimage.measure import label, regionprops


@dataclass
class StoneFeature:
    id: int
    area_px: int
    area_mm2: float
    max_diameter_px: float
    max_diameter_mm: float
    equivalent_diameter_mm: float
    bbox: tuple[int, int, int, int]          # (min_row, min_col, max_row, max_col)
    centroid: tuple[float, float]            # (row, col)
    centroid_norm: tuple[float, float]       # (x/w, y/h) in [0,1]
    zone: str
    volume_mm3: float
    circularity: float
    solidity: float
    eccentricity: float
    mean_intensity: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StoneMeasurements:
    stone_count: int
    total_area_px: int
    total_area_mm2: float
    largest_diameter_mm: float
    total_volume_mm3: float
    stones: list[StoneFeature] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["stones"] = [s.to_dict() for s in self.stones]
        return d


def binarize(mask: np.ndarray, threshold: int = 0) -> np.ndarray:
    """Return a uint8 {0,1} mask from any grayscale/probability mask."""
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.dtype != np.uint8:
        mask = (mask * 255).astype(np.uint8) if mask.max() <= 1.0 else mask.astype(np.uint8)
    return (mask > threshold).astype(np.uint8)


def _zone(x_norm: float, y_norm: float) -> str:
    """Coarse anatomical zone label from normalised centroid position."""
    col = "central" if 0.33 <= x_norm <= 0.66 else ("left" if x_norm < 0.33 else "right")
    row = "upper" if y_norm < 0.33 else ("lower" if y_norm > 0.66 else "mid")
    if col == "central" and row == "mid":
        return "central/hilar"
    return f"{row}-{col}"


def extract_features(
    mask: np.ndarray,
    image: np.ndarray | None = None,
    pixel_spacing_mm: float = 0.7,
    slice_thickness_mm: float = 3.0,
    min_area_px: int = 8,
    mask_threshold: int = 0,
) -> StoneMeasurements:
    """Extract quantitative stone features from a binary mask."""
    binmask = binarize(mask, mask_threshold)
    h, w = binmask.shape[:2]

    labeled = label(binmask)
    intensity = None
    if image is not None:
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.shape[:2] != binmask.shape[:2]:
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        intensity = image

    regions = [r for r in regionprops(labeled, intensity_image=intensity)
               if r.area >= min_area_px]

    stones: list[StoneFeature] = []
    for i, r in enumerate(regions, start=1):
        area_px = int(r.area)
        area_mm2 = area_px * (pixel_spacing_mm ** 2)

        # Max diameter via convex hull / feret-like measurement on contour
        max_diam_px = _max_feret_diameter(r)
        max_diam_mm = max_diam_px * pixel_spacing_mm
        eq_diam_mm = r.equivalent_diameter * pixel_spacing_mm

        perimeter = max(r.perimeter, 1e-6)
        circularity = float(np.clip(4 * np.pi * r.area / (perimeter ** 2), 0, 1))
        solidity = float(r.solidity)
        eccentricity = float(r.eccentricity)

        cy, cx = r.centroid
        x_norm, y_norm = cx / w, cy / h

        # Single-slice volume estimate: area * slice thickness (mm^3)
        volume_mm3 = area_mm2 * slice_thickness_mm

        mean_int = float(r.mean_intensity) if intensity is not None else 0.0

        stones.append(StoneFeature(
            id=i,
            area_px=area_px,
            area_mm2=round(area_mm2, 3),
            max_diameter_px=round(max_diam_px, 2),
            max_diameter_mm=round(max_diam_mm, 3),
            equivalent_diameter_mm=round(eq_diam_mm, 3),
            bbox=tuple(int(v) for v in r.bbox),
            centroid=(round(float(cy), 2), round(float(cx), 2)),
            centroid_norm=(round(x_norm, 4), round(y_norm, 4)),
            zone=_zone(x_norm, y_norm),
            volume_mm3=round(volume_mm3, 3),
            circularity=round(circularity, 4),
            solidity=round(solidity, 4),
            eccentricity=round(eccentricity, 4),
            mean_intensity=round(mean_int, 2),
        ))

    stones.sort(key=lambda s: s.area_px, reverse=True)
    total_area_px = sum(s.area_px for s in stones)
    return StoneMeasurements(
        stone_count=len(stones),
        total_area_px=total_area_px,
        total_area_mm2=round(total_area_px * (pixel_spacing_mm ** 2), 3),
        largest_diameter_mm=round(max((s.max_diameter_mm for s in stones), default=0.0), 3),
        total_volume_mm3=round(sum(s.volume_mm3 for s in stones), 3),
        stones=stones,
    )


def _max_feret_diameter(region) -> float:
    """Approximate maximum Feret diameter as the longest pairwise distance
    between convex-hull boundary points of the region."""
    try:
        coords = region.coords  # (row, col)
        if len(coords) <= 2:
            return float(region.equivalent_diameter)
        pts = coords[:, ::-1].astype(np.int32)  # (x, y) for cv2
        hull = cv2.convexHull(pts)
        hp = hull.reshape(-1, 2).astype(np.float64)
        if len(hp) < 2:
            return float(region.equivalent_diameter)
        # Pairwise max distance on hull points (hull is small)
        diff = hp[:, None, :] - hp[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=2))
        return float(dist.max())
    except Exception:
        return float(region.equivalent_diameter)
