# DeepStone — Software Requirements Specification (SRS)

**Version:** 0.2 · Based on IEEE 830 structure (condensed for a capstone).

## 1. Introduction
### 1.1 Purpose
Specify the software requirements for DeepStone Phases 4–8: binary classification,
segmentation, feature extraction, the Kidney Stone Complexity Index (KSCI), and
the web/deployment layer.
### 1.2 Scope
DeepStone ingests a CT slice and outputs a classification, a stone segmentation
mask, quantitative measurements, a KSCI score/grade, and a PDF report, via a CLI,
a REST API, and a browser UI.
### 1.3 Definitions
- **KSCI** — Kidney Stone Complexity Index (0–100).
- **Dice / IoU** — overlap metrics for segmentation.
- **Non-stone** — union of normal, cyst, tumor classes.

## 2. Overall description
### 2.1 Product perspective
A modular Python package (`deepstone`) with thin CLI scripts, a FastAPI service,
and a React client. All behaviour is driven by `config/config.yaml`.
### 2.2 Product functions
Classify → segment → measure → score (KSCI) → report.
### 2.3 User classes
Researchers/students (operate + extend), clinician-collaborators (consume reports),
examiners (verify).
### 2.4 Operating environment
Python 3.10+, PyTorch 2.x (CPU or CUDA), Node 20+ for the frontend, Docker optional.
### 2.5 Constraints
Single-slice analysis; research-use disclaimer; dataset licences respected.
### 2.6 Assumptions & dependencies
Datasets are available locally; pixel spacing is known or uses a configured default.

## 3. Specific requirements
### 3.1 External interfaces
- **CLI:** `scripts/0X_*.py`, `scripts/09_run_inference.py <image>`.
- **REST API:**
  - `GET /` → health + model-loaded flags.
  - `POST /analyze` (multipart `file`, optional `force_segment`) → JSON with
    classification, segmentation meta, measurements, ksci, and base64 CT/overlay.
  - `POST /report` (multipart `file`, `case_id`) → `application/pdf`.
- **Web UI:** upload control, Analyze / Download-PDF actions, result panels.
- **Config:** `config.yaml` blocks `classification`, `segmentation`, `features`,
  `ksci`, `deployment`.

### 3.2 Functional requirements
**F-CLS** Remap to binary; train transfer-learning CNN; early stopping on val
accuracy; save best checkpoint + metrics JSON + confusion matrix.
**F-SEG** Pair image/mask by filename stem; split via config ratios/seed; train
U-Net (BCE+Dice); report Dice/IoU; save overlays.
**F-FEAT** From a binary mask compute per-stone {area, max/eq diameter, bbox,
centroid, zone, volume, circularity, solidity, eccentricity, mean intensity} and
aggregates {count, total area, largest diameter, total volume}.
**F-KSCI** Compute weighted composite of size, area, count, location, shape;
clip to 0–100; map to Low/Moderate/High via bands.
**F-INFER** Compose classify→segment→measure→KSCI with lazy, cached model loads
and Otsu fallback when checkpoints are absent.
**F-REPORT** Render a PDF with banner, images, tables, KSCI breakdown, disclaimer.

### 3.3 Performance requirements
- Inference ≤ 2 s/slice on CPU at 256²; API request ≤ 3 s including PDF.
- Training scales with GPU; batch sizes configurable.

### 3.4 Quality attributes
- **Reliability:** deterministic seeds; smoke tests must pass.
- **Portability:** CPU-only capable; headless OpenCV in the container.
- **Security/Privacy:** no persistence of uploads beyond the generated report;
  CORS configurable; not for identifiable patient data.
- **Maintainability:** single source of config; typed dataclasses for outputs.

### 3.5 Data requirements
- Classification: folder-per-class PNGs after Phase 2.
- Segmentation: `image/` + `label/` pairs; masks binarised at `mask_threshold`.
- Physical units derived via `pixel_spacing_mm`, `slice_thickness_mm`.

## 4. Verification
`tests/test_smoke.py` validates feature extraction, KSCI range/monotonicity,
binary remap, PDF generation, and (if torch present) U-Net/classifier forward
passes. Training scripts emit metric JSONs used for acceptance against §7 of the PRD.
