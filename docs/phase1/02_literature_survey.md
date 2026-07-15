# Literature Survey

## Overview

This survey summarizes 20+ key papers and projects on AI-based kidney stone detection using CT and related imaging modalities.

## Key Research Areas

### 1. Classification-Based Approaches

| Study | Method | Dataset | Key Finding |
|-------|--------|---------|-------------|
| Nazmul et al. (Kaggle CT Kidney) | CNN classification | 12,446 CT images | 4-class baseline for normal/cyst/tumor/stone |
| Scientific Reports (2025) | VGG16, ResNet50, InceptionV3 | Kaggle CT Kidney | Transfer learning achieves >95% accuracy with augmentation |
| GitHub: 01Ekta/Kidney-Stone-Detection | Segmentation + Enhancement | Kaggle CT Kidney | Multiple segmentation methods compared |

### 2. Segmentation Approaches

- **Threshold-based:** Otsu binarization for stone region extraction
- **Watershed segmentation:** Separates overlapping stone/tissue regions
- **U-Net / DeepLab:** End-to-end semantic segmentation (emerging trend)

### 3. Object Detection

- **YOLO-based detection** on bounding-box annotated kidney stone datasets (Roboflow/Kaggle)
- Enables localization + size estimation for quantitative metrics

### 4. Image Enhancement & Preprocessing

Common techniques in literature:
- Histogram equalization / CLAHE for contrast
- Gaussian filtering for denoising
- Resize to 224×224 or 512×512
- Augmentation: rotation, flip, zoom, brightness

### 5. Quantitative Assessment Gap

Most papers report **accuracy, precision, recall, F1, confusion matrix** — but few propose a **unified complexity index** combining:
- Stone size (area/volume proxy)
- Shape irregularity (circularity, eccentricity)
- Density variance (HU proxy from pixel intensity)
- Spatial distribution (location within kidney)

## Research Trends (2020–2025)

1. Shift from handcrafted features → **transfer learning** (ResNet, EfficientNet, Vision Transformers)
2. Growing use of **public datasets** (Kaggle, Mendeley) for reproducibility
3. Interest in **explainability** (Grad-CAM, attention maps)
4. Limited work on **treatment-oriented quantitative scoring**

## References (Selected)

1. CT Kidney Dataset — Kaggle: `nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone`
2. Kidney Stone Bounding Box Dataset — Kaggle: `safurahajiheidari/kidney-stone-images`
3. Fine-tuned DL models for kidney conditions — *Scientific Reports* (2025)
4. 01Ekta/Kidney-Stone-Detection — GitHub segmentation & enhancement project
5. OpenMedLab Awesome Medical Dataset — KidneyStone.md resource

## Conclusion

Strong foundation exists for **classification and detection**, but a **quantitative complexity index (KSCI)** integrated with a reproducible preprocessing pipeline represents a clear research gap — the core novelty of DeepStone.
