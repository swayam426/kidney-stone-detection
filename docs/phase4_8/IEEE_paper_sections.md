# DeepStone — IEEE-style Paper Sections (Draft)

*Working title:* **DeepStone: Automated Kidney-Stone Detection, Segmentation, and
a Kidney Stone Complexity Index for Quantitative CT Assessment.**

## Abstract
Kidney-stone assessment on non-contrast CT is central to urological management,
yet reporting of stone burden and complexity remains qualitative and observer-
dependent. We present DeepStone, an end-to-end pipeline that (i) classifies CT
slices as stone vs non-stone using a transfer-learning CNN, (ii) segments the
stone with a U-Net, (iii) extracts quantitative measurements in physical units,
and (iv) computes a novel **Kidney Stone Complexity Index (KSCI)** combining
stone size, total area burden, count, anatomical location, and shape irregularity
into a single 0–100 score with an interpretable grade. The system is delivered as
a reproducible, config-driven package with a web application and automated PDF
reporting. We describe the method, the KSCI formulation, and an evaluation
protocol on public CT-kidney and stone-segmentation datasets.

## I. Introduction
Urolithiasis affects a large fraction of the population and recurs frequently.
Treatment selection (observation, medical expulsive therapy, SWL, ureteroscopy,
PCNL) depends heavily on stone size, number, and location. Automated tools mostly
stop at detection or classification and rarely produce a standardized complexity
summary. DeepStone closes this gap by coupling detection and segmentation with an
explicit, transparent complexity index designed for reproducibility and clinician
interpretability. Contributions: (1) a binary detection + U-Net segmentation
pipeline for CT stones; (2) the KSCI, a weighted, component-wise complexity score;
(3) an open, deployable reference implementation with reporting.

## II. Related Work
Prior work spans CNN classification of the CT-Kidney dataset (normal/cyst/tumor/
stone), U-Net-family segmentation for small lesions, and radiomics-style shape/
intensity descriptors. Clinical scoring systems (e.g., S.T.O.N.E., Guy's Stone
Score) inspire KSCI but require manual inputs; KSCI instead derives its components
automatically from the segmentation mask.

## III. Data
- **Classification dataset:** CT-Kidney (Normal, Cyst, Tumor, Stone). The three
  non-stone classes are merged to form the negative class, aligning the task with
  detection and mitigating multi-class confusion.
- **Segmentation dataset:** paired CT images and stone masks (`image/`, `label/`;
  512×512). Masks are binarised (non-zero → stone). Split 70/15/15 by fixed seed.
- **Preprocessing:** grayscale, resize, denoise, CLAHE contrast enhancement,
  normalisation; augmentation (flips, rotation, brightness, zoom) on train.

## IV. Methods
### A. Detection (classification)
An ImageNet-pretrained backbone (ResNet-18 default) with a 2-way head; grayscale
CT replicated to 3 channels and ImageNet-normalised. Inverse-frequency class
weights counter stone scarcity. AdamW + ReduceLROnPlateau; early stopping on
validation accuracy.
### B. Segmentation
A compact U-Net (configurable width, skip connections, bilinear size matching)
trained with a combined BCE + soft-Dice loss. Metrics: Dice and IoU at 0.5.
### C. Feature extraction
Connected-component analysis (scikit-image) yields per-stone area, equivalent and
maximum Feret diameter (via convex hull), bounding box, centroid, solidity,
eccentricity, and circularity. Physical units use in-plane spacing; a coarse
single-slice volume is area × slice thickness.
### D. Kidney Stone Complexity Index (KSCI)
KSCI aggregates five normalised components:
```
KSCI = 100 · ( w_size·S + w_area·A + w_count·C + w_location·L + w_shape·Sh )
```
- **S (size):** largest maximum diameter mapped between clinical anchors
  (default 5 mm → 20 mm).
- **A (area):** total stone area normalised to a saturation burden.
- **C (count):** number of distinct stones (1 → many), saturating at 5.
- **L (location):** maximal centrality across stones (central/hilar → higher).
- **Sh (shape):** 1 − mean(circularity, solidity) of the dominant stone.

Weights default to (0.30, 0.20, 0.15, 0.15, 0.20) and are configurable. The score
maps to **Low (<33), Moderate (<66), High (≥66)**. KSCI is transparent (each term
is inspectable) and reproducible (deterministic from the mask + config).

## V. System & Deployment
A Python package exposes the pipeline; a FastAPI service provides `/analyze` and
`/report`; a React client renders the overlay, measurements, and KSCI gauge and
downloads a PDF. Docker Compose runs the full stack. Model loading is lazy and
cached; before training, an Otsu fallback keeps the app functional.

## VI. Experimental Protocol
Train/evaluate on the fixed splits. Report classifier accuracy, ROC-AUC, and
confusion matrix; segmentation Dice/IoU; and KSCI distribution/grade histogram on
the test set (ground-truth vs predicted masks). Ablate KSCI weights and compare
predicted-mask KSCI against ground-truth-mask KSCI (agreement / correlation).

## VII. Results (to be completed after training)
*Placeholders:* classifier accuracy = __, ROC-AUC = __; U-Net Dice = __, IoU = __;
KSCI GT-vs-pred correlation = __. Populate from `outputs/statistics/*_metrics.json`.

## VIII. Discussion
Strengths: interpretability, reproducibility, deployability. Limitations: single-
slice volume estimate, annotation noise for sub-centimetre stones, dependence on
accurate pixel spacing, and lack of external multi-scanner validation.

## IX. Conclusion & Future Work
DeepStone unifies detection, segmentation, and a novel complexity index into a
deployable system. Future work: 3-D volumetric KSCI across a CT series, HU-based
composition estimation, and prospective clinical correlation with intervention
outcomes.

## Ethics & Disclaimer
Research/educational use only; not a validated clinical device. Use de-identified
data and respect dataset licences.
