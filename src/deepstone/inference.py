"""
End-to-end DeepStone inference pipeline (used by the CLI and the FastAPI app).

    CT image
      -> classify (stone / non_stone)
      -> [if stone] segment stone mask (U-Net)
      -> extract quantitative features
      -> compute KSCI

Model checkpoints are loaded lazily and cached. If a checkpoint is missing the
pipeline degrades gracefully (classification-only, or Otsu-fallback mask) so the
app still runs before training has been done.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import PROJECT_ROOT, load_config
from .features import extract_features
from .ksci import compute_ksci


@dataclass
class PipelineResult:
    classification: dict[str, Any]
    segmentation: dict[str, Any] = field(default_factory=dict)
    measurements: dict[str, Any] = field(default_factory=dict)
    ksci: dict[str, Any] = field(default_factory=dict)
    mask: np.ndarray | None = None            # binary mask at original size
    overlay: np.ndarray | None = None         # BGR overlay for display

    def to_dict(self) -> dict[str, Any]:
        return {"classification": self.classification,
                "segmentation": self.segmentation,
                "measurements": self.measurements,
                "ksci": self.ksci}


class DeepStonePipeline:
    def __init__(self, config: dict | None = None, device: str | None = None):
        self.cfg = config or load_config()
        self._clf = None
        self._clf_meta = None
        self._seg = None
        self._seg_meta = None
        self._torch = None
        self.device = device

    # -- lazy torch import so non-torch environments can import this module --
    @property
    def torch(self):
        if self._torch is None:
            import torch
            self._torch = torch
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._torch

    def _resolve(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / rel

    # ---------------- model loading ----------------
    def load_classifier(self):
        if self._clf is not None:
            return
        ckpt_path = self._resolve(self.cfg["deployment"]["classifier_checkpoint"])
        if not ckpt_path.exists():
            return  # torch-free graceful degradation before training
        from .models import build_classifier
        ckpt = self.torch.load(ckpt_path, map_location=self.device)
        model = build_classifier(ckpt["backbone"], len(ckpt["classes"]), pretrained=False)
        model.load_state_dict(ckpt["model_state"])
        model.to(self.device).eval()
        self._clf = model
        self._clf_meta = ckpt

    def load_segmenter(self):
        if self._seg is not None:
            return
        ckpt_path = self._resolve(self.cfg["deployment"]["segmentation_checkpoint"])
        if not ckpt_path.exists():
            return  # torch-free graceful degradation (Otsu fallback used)
        from .models.unet import UNet
        ckpt = self.torch.load(ckpt_path, map_location=self.device)
        model = UNet(ckpt["in_channels"], 1, ckpt["base_channels"])
        model.load_state_dict(ckpt["model_state"])
        model.to(self.device).eval()
        self._seg = model
        self._seg_meta = ckpt

    # ---------------- steps ----------------
    def classify(self, gray: np.ndarray) -> dict[str, Any]:
        self.load_classifier()
        classes = self.cfg["classification"]["binary_classes"]
        if self._clf is None:
            return {"available": False, "label": "unknown", "stone_probability": None,
                    "note": "classifier checkpoint not found; run Phase 4 training"}
        size = tuple(self._clf_meta["input_size"])
        x = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = np.stack([x, x, x], axis=0)
        mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
        x = (x - mean) / std
        t = self.torch.from_numpy(x)[None].to(self.device)
        with self.torch.no_grad():
            prob = self.torch.softmax(self._clf(t), dim=1)[0].cpu().numpy()
        model_classes = self._clf_meta["classes"]
        stone_idx = model_classes.index("stone") if "stone" in model_classes else 1
        label = model_classes[int(prob.argmax())]
        return {"available": True, "label": label,
                "stone_probability": float(prob[stone_idx]),
                "probabilities": {c: float(p) for c, p in zip(model_classes, prob)}}

    def segment(self, gray: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Return a full-resolution binary mask and metadata."""
        h, w = gray.shape[:2]
        self.load_segmenter()
        if self._seg is None:
            # Otsu fallback so the pipeline still produces a mask pre-training
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return (binary > 0).astype(np.uint8), {"available": False, "method": "otsu_fallback"}
        size = tuple(self._seg_meta["input_size"])
        x = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        t = self.torch.from_numpy(x[None, None]).to(self.device)
        with self.torch.no_grad():
            prob = self.torch.sigmoid(self._seg(t))[0, 0].cpu().numpy()
        mask_small = (prob > 0.5).astype(np.uint8)
        mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask, {"available": True, "method": "unet",
                      "foreground_fraction": float(mask.mean())}

    def make_overlay(self, gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        colour = np.zeros_like(bgr)
        colour[mask > 0] = (0, 0, 255)
        overlay = cv2.addWeighted(bgr, 0.75, colour, 0.25, 0)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 255), 1)
        return overlay

    # ---------------- full pipeline ----------------
    def run(self, image: np.ndarray, force_segment: bool = False) -> PipelineResult:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

        cls = self.classify(gray)
        result = PipelineResult(classification=cls)

        is_stone = (cls.get("label") == "stone") or (not cls.get("available")) or force_segment
        if not is_stone:
            result.ksci = {"score": 0.0, "grade": "None",
                           "note": "classified non-stone; segmentation skipped"}
            return result

        mask, seg_meta = self.segment(gray)
        result.segmentation = seg_meta
        result.mask = mask
        result.overlay = self.make_overlay(gray, mask)

        measurements = extract_features(
            mask, gray,
            pixel_spacing_mm=self.cfg["features"]["pixel_spacing_mm"],
            slice_thickness_mm=self.cfg["features"]["slice_thickness_mm"],
            min_area_px=self.cfg["features"]["min_stone_area_px"],
        )
        result.measurements = measurements.to_dict()
        result.ksci = compute_ksci(measurements, self.cfg["ksci"]).to_dict()
        return result
