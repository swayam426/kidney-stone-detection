"""
Kidney Stone Complexity Index (KSCI) - the DeepStone research novelty.

KSCI is a composite 0-100 score summarising how clinically complex a stone
burden is, computed from the segmentation-derived measurements (Phase 6).

Five weighted components (weights configurable, sum to 1):

    size      largest-stone maximum diameter, anchored to clinical bands (mm)
    area      total stone burden (sum of areas) relative to the renal field
    count     number of distinct stones (single vs multiple/staghorn tendency)
    location  spatial position (central / hilar stones are harder to clear)
    shape     irregularity = 1 - mean(circularity, solidity)

    KSCI = 100 * (w_size*S + w_area*A + w_count*C + w_location*L + w_shape*Sh)

A higher score => more complex / harder-to-treat stone burden. The score is
mapped to a Low / Moderate / High grade via config bands.

This is a *research* index for quantitative triage support, not a validated
clinical decision instrument.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import cv2
import numpy as np

from .features import StoneMeasurements, extract_features


DEFAULT_WEIGHTS = {
    "size_weight": 0.30,
    "area_weight": 0.20,
    "count_weight": 0.15,
    "location_weight": 0.15,
    "shape_weight": 0.20,
}


@dataclass
class KSCIResult:
    score: float
    grade: str
    size_component: float
    area_component: float
    count_component: float
    location_component: float
    shape_component: float
    stone_count: int
    largest_diameter_mm: float
    total_area_mm2: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _grade(score: float, bands: dict[str, float]) -> str:
    low = bands.get("low", 33)
    moderate = bands.get("moderate", 66)
    if score < low:
        return "Low"
    if score < moderate:
        return "Moderate"
    return "High"


def compute_ksci(measurements: StoneMeasurements,
                 ksci_cfg: dict | None = None) -> KSCIResult:
    """Compute KSCI from Phase-6 :class:`StoneMeasurements`.

    Parameters
    ----------
    measurements : StoneMeasurements
        Output of :func:`deepstone.features.extract_features`.
    ksci_cfg : dict
        The ``ksci`` block from config.yaml (weights + anchors + bands).
    """
    cfg = {**DEFAULT_WEIGHTS,
           "size_small_mm": 5.0, "size_large_mm": 20.0,
           "grade_bands": {"low": 33, "moderate": 66}}
    if ksci_cfg:
        cfg.update(ksci_cfg)

    if measurements.stone_count == 0:
        return KSCIResult(0.0, "None", 0, 0, 0, 0, 0, 0, 0.0, 0.0)

    # --- size: largest diameter mapped between clinical anchors ---
    small, large = cfg["size_small_mm"], cfg["size_large_mm"]
    d = measurements.largest_diameter_mm
    size_c = float(np.clip((d - small) / max(large - small, 1e-6), 0, 1))

    # --- area: total burden, saturating around ~500 mm^2 of stone ---
    area_c = float(np.clip(measurements.total_area_mm2 / 500.0, 0, 1))

    # --- count: 1 stone -> low, saturates around 5 stones ---
    count_c = float(np.clip((measurements.stone_count - 1) / 4.0, 0, 1))

    # --- location: worst (max) centrality across stones ---
    loc_scores = []
    for s in measurements.stones:
        x, y = s.centroid_norm
        dist = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)   # 0 at centre
        loc_scores.append(float(np.clip(1 - dist / 0.5, 0, 1)))
    location_c = max(loc_scores) if loc_scores else 0.0

    # --- shape: irregularity from largest stone (1 - mean(circularity, solidity)) ---
    largest = measurements.stones[0]
    regularity = np.mean([largest.circularity, largest.solidity])
    shape_c = float(np.clip(1 - regularity, 0, 1))

    raw = (cfg["size_weight"] * size_c
           + cfg["area_weight"] * area_c
           + cfg["count_weight"] * count_c
           + cfg["location_weight"] * location_c
           + cfg["shape_weight"] * shape_c)
    score = float(np.clip(raw * 100, 0, 100))

    return KSCIResult(
        score=round(score, 2),
        grade=_grade(score, cfg["grade_bands"]),
        size_component=round(size_c, 4),
        area_component=round(area_c, 4),
        count_component=round(count_c, 4),
        location_component=round(location_c, 4),
        shape_component=round(shape_c, 4),
        stone_count=measurements.stone_count,
        largest_diameter_mm=measurements.largest_diameter_mm,
        total_area_mm2=measurements.total_area_mm2,
    )


def compute_ksci_from_mask(mask: np.ndarray, image: np.ndarray | None = None,
                           feature_cfg: dict | None = None,
                           ksci_cfg: dict | None = None):
    """Convenience: run Phase-6 feature extraction then KSCI in one call."""
    fc = feature_cfg or {}
    measurements = extract_features(
        mask, image,
        pixel_spacing_mm=fc.get("pixel_spacing_mm", 0.7),
        slice_thickness_mm=fc.get("slice_thickness_mm", 3.0),
        min_area_px=fc.get("min_stone_area_px", 8),
    )
    return compute_ksci(measurements, ksci_cfg), measurements


def compute_ksci_from_image(image: np.ndarray) -> KSCIResult:
    """Rough KSCI from a raw grayscale image via Otsu thresholding.

    Only a fallback for when no segmentation mask is available. Prefer
    compute_ksci / compute_ksci_from_mask.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return compute_ksci_from_mask(binary, gray)[0]
