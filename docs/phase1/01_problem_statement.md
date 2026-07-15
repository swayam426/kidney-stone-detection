# Problem Statement

## Background

Kidney stones (nephrolithiasis) affect approximately 1 in 10 people globally and are a leading cause of urological emergency visits. Computed Tomography (CT) is the gold standard for detecting and characterizing kidney stones due to its high sensitivity and ability to reveal stone size, location, and composition.

## Problem

Despite advances in medical imaging, kidney stone assessment remains largely **qualitative** and **subjective**:

1. **Manual interpretation** of CT slices is time-consuming and prone to inter-observer variability.
2. Existing AI systems focus on **binary detection** or **4-class classification** (normal/cyst/tumor/stone) without **quantitative complexity scoring**.
3. There is no standardized metric to assess **stone complexity** for treatment planning (e.g., surgical difficulty, lithotripsy suitability).
4. Preprocessing pipelines vary widely across studies, limiting reproducibility and fair comparison.

## Research Question

Can a deep learning and image processing pipeline automatically detect kidney stones in CT images and provide a **quantitative Kidney Stone Complexity Index (KSCI)** that correlates with clinical treatment difficulty?

## Scope

- **Input:** 2D CT kidney images (public Kaggle dataset)
- **Output:** Stone detection/classification + KSCI score + preprocessing pipeline
- **Exclusions (future work):** 3D volumetric CT, DICOM integration, clinical validation on hospital data

## Significance

Automated detection with quantitative assessment can support:
- Faster triage in emergency settings
- Consistent treatment planning
- Research reproducibility for capstone, publication, and patent applications
