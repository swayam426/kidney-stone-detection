# Research Gap Analysis

## Existing Solutions — What They Do Well

| Capability | Maturity | Examples |
|------------|----------|----------|
| 4-class kidney CT classification | High | ResNet, VGG16 on Kaggle dataset |
| Binary stone vs. non-stone | Medium | Filtered subsets of multi-class data |
| Image enhancement (CLAHE, denoise) | High | Standard OpenCV/scikit-image pipelines |
| Object detection with bounding boxes | Medium | YOLO on Roboflow/Kaggle annotations |

## Identified Gaps

### Gap 1: No Standardized Complexity Metric
Existing systems output class labels or bounding boxes but do **not** produce a unified **Kidney Stone Complexity Index (KSCI)** for treatment planning.

### Gap 2: Inconsistent Preprocessing
Studies use different resize dimensions (227, 224, 512), augmentation strategies, and enhancement methods — making cross-study comparison difficult.

### Gap 3: Limited Quantitative Features
Stone **size** is sometimes estimated, but **shape irregularity**, **density variance**, and **spatial distribution** are rarely combined into one interpretable score.

### Gap 4: Reproducible End-to-End Pipeline
Most repos provide model code only — not a complete phased pipeline from Kaggle download → clean split → preprocess → metrics.

### Gap 5: Patent-Ready Novelty
Few projects define a **novel composite index** with documented formula, weights, and validation protocol suitable for IP protection.

## DeepStone Contribution

DeepStone addresses these gaps by providing:

1. **KSCI** — Kidney Stone Complexity Index (novel composite metric)
2. **Reproducible 3-phase pipeline** — download, prepare, preprocess
3. **Documented configuration** — YAML-driven, version-controlled
4. **Research deliverables** — problem statement through preprocessing, ready for Phase 4 (model training)

## Validation Strategy (Future Phases)

- Correlate KSCI with stone pixel area and classifier confidence
- Compare preprocessing variants via ablation study
- Benchmark against published Kaggle baseline accuracies
