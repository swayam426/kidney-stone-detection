# DeepStone — Product Requirements Document (PRD)

**Version:** 0.2 (Phases 4–8) · **Status:** Draft for capstone submission

## 1. Problem & vision
Non-contrast CT is the reference standard for kidney-stone diagnosis, but manual
review is time-consuming and stone burden is reported inconsistently. DeepStone
turns a CT slice into a structured, quantitative assessment: is a stone present,
where is it, how big is it, and how complex is the burden — summarised as a single
interpretable index (KSCI) plus a shareable PDF report.

## 2. Goals
- **G1** Detect stone vs non-stone on a CT slice with high recall for stones.
- **G2** Segment the stone region to a pixel mask.
- **G3** Derive clinically meaningful measurements (size, area, count, location, volume).
- **G4** Produce a novel, reproducible **Kidney Stone Complexity Index**.
- **G5** Expose the pipeline through a simple web app + PDF report.
- **G6** Be reproducible and deployable (config-driven, Dockerised).

## 3. Non-goals
- Not a diagnostic medical device; no regulatory claims.
- No 3-D volumetric reconstruction across a full CT series (single-slice v0.2).
- No patient-data storage / PACS integration in this release.

## 4. Users & use cases
- **Researcher / student (primary):** run the pipeline, reproduce metrics, extend KSCI.
- **Clinician-collaborator (secondary):** upload a slice, read the report, sanity-check.
- **Reviewer / examiner:** verify novelty, reproducibility, and results.

## 5. Functional requirements
| ID | Requirement |
|----|-------------|
| FR1 | Remap the 4-class dataset into `{non_stone, stone}` preserving the split. |
| FR2 | Train + evaluate a binary classifier; report accuracy, ROC-AUC, confusion matrix. |
| FR3 | Train + evaluate a U-Net; report Dice and IoU; save qualitative overlays. |
| FR4 | Extract per-stone and aggregate features in physical units (mm). |
| FR5 | Compute KSCI (0–100) with 5 weighted components + Low/Moderate/High grade. |
| FR6 | Single-image CLI producing JSON + PDF. |
| FR7 | REST API: `/analyze` (JSON) and `/report` (PDF). |
| FR8 | Web UI: upload, view overlay, measurements, KSCI, download report. |
| FR9 | Graceful degradation before models are trained (Otsu fallback mask). |

## 6. Non-functional requirements
- **Reproducibility:** fixed seeds; all settings in `config.yaml`.
- **Performance:** single-image inference < 2 s on CPU (256² U-Net).
- **Portability:** runs on CPU; GPU optional for training.
- **Maintainability:** typed, documented modules; smoke tests.

## 7. Success metrics
- Classifier: stone recall ≥ 0.95, accuracy ≥ 0.95 on held-out test.
- Segmentation: test Dice ≥ 0.75 on the stone-mask dataset.
- KSCI: monotonic in size/area/count on synthetic checks; stable grade bands.
- Usability: upload-to-report in ≤ 3 clicks.

## 8. Risks & mitigations
- **Class imbalance (few stones):** auto inverse-frequency class weights.
- **Tiny stones / annotation noise:** `min_stone_area_px` filter; nearest-neighbour mask resize.
- **Domain shift (scanner/spacing):** pixel spacing configurable; CLAHE preprocessing.
- **Overfitting on small seg set:** augmentation, early stopping on val Dice.

## 9. Release scope (v0.2)
Phases 4–8 delivered as code + docs. Trained weights are produced by the user on
their machine/GPU (this release ships the training + serving code, not weights).
