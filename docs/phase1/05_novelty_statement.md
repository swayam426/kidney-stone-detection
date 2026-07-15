# Novelty Statement

## Project Title

**DeepStone: AI-Based Kidney Stone Detection and Quantitative Assessment Using Deep Learning and Image Processing**

## Core Innovation: Kidney Stone Complexity Index (KSCI)

### What Is Novel?

DeepStone introduces the **Kidney Stone Complexity Index (KSCI)** — a first-of-its-kind composite metric that quantifies kidney stone severity from CT images using interpretable image features, beyond simple binary detection or multi-class labels.

### KSCI Formula (Proposed)

```
KSCI = w₁·S_norm + w₂·(1 - C_circ) + w₃·D_var + w₄·L_score
```

Where:
- **S_norm** — Normalized stone area (size component)
- **C_circ** — Circularity (4π·Area/Perimeter²); lower circularity → more irregular shape
- **D_var** — Intensity variance within stone region (density proxy)
- **L_score** — Spatial location score (proximity to critical anatomical zones)
- **w₁…w₄** — Configurable weights (default: 0.35, 0.25, 0.20, 0.20)

### Why KSCI Is Novel

| Existing Approach | DeepStone (KSCI) |
|-------------------|------------------|
| Binary: stone / no stone | Continuous complexity score 0–100 |
| Class label only | Multi-factor quantitative assessment |
| Subjective clinician grading | Reproducible, algorithmic scoring |
| No standardized metric | Configurable, documented formula |

### Additional Novel Elements

1. **Integrated Pipeline:** Single reproducible workflow from Kaggle download → KSCI computation
2. **YAML-Driven Configuration:** All hyperparameters version-controlled for research reproducibility
3. **Modular Architecture:** Separation of data prep, preprocessing, and metrics for patent claim structuring

## Patent Considerations

Potential patent claims may cover:
- Method for computing KSCI from CT image segmentation masks
- System combining deep learning classification with KSCI-based treatment recommendation
- Automated preprocessing pipeline optimized for kidney stone CT analysis

## Publication Angle

- **Capstone:** Complete phased implementation with evaluation metrics
- **Journal:** Comparison of KSCI against clinician assessments (future clinical validation)
- **Conference:** Ablation study on preprocessing impact on detection accuracy

## Differentiation from Prior Art

Prior Kaggle/GitHub projects (e.g., 01Ekta/Kidney-Stone-Detection) focus on segmentation and classification. **None propose a unified complexity index** suitable for treatment planning — this is DeepStone's primary research contribution.
