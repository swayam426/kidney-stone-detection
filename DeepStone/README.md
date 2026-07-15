# DeepStone: AI-Based Kidney Stone Detection and Quantitative Assessment

Deep-learning and image-processing pipeline for kidney-stone **detection**,
**segmentation**, and **quantitative assessment** on CT imaging — culminating in
a novel **Kidney Stone Complexity Index (KSCI)** and a deployable web app with
PDF reporting.

## Project Phases

| Phase | Focus | Status |
|------|-------|--------|
| 1 | Research & Problem Definition | Complete (`docs/phase1/`) |
| 2 | Dataset Collection & Preparation | Complete (`scripts/01`, `02`) |
| 3 | Image Preprocessing | Complete (`scripts/03`) |
| 4 | **Binary Classification (Stone vs Non-Stone)** | Complete (`scripts/04`, `05`) |
| 5 | **Segmentation (U-Net)** | Complete (`scripts/06`, `07`) |
| 6 | **Feature Extraction** | Complete (`src/deepstone/features.py`) |
| 7 | **KSCI — Novelty** | Complete (`src/deepstone/ksci.py`) |
| 8 | **Web App + PDF Report + Deployment** | Complete (`backend/`, `frontend/`, Docker) |

## What's new in v0.2 (Phases 4–8)

- **Binary classification.** The four source classes are remapped so that
  `normal + cyst + tumor → non_stone` and `stone → stone`, matching the project's
  detection goal. A transfer-learning CNN (ResNet/EfficientNet/MobileNet) is
  trained on the two-class split.
- **Segmentation.** A compact U-Net is trained on an image/mask stone dataset
  (the uploaded archive: `data/image` + `data/label`) to produce a stone mask.
- **Feature extraction.** From the mask we compute area, max/equivalent diameter,
  bounding box, centroid + anatomical zone, single-slice volume estimate, stone
  count, and shape descriptors (circularity, solidity, eccentricity) — in mm.
- **KSCI (novelty).** A composite 0–100 index from five weighted components —
  **size, area, count, location, shape irregularity** — with a Low/Moderate/High
  grade. This is the main research contribution.
- **Web application.** FastAPI backend + React (Vite) frontend. Upload a CT →
  prediction → segmentation → measurements → KSCI → downloadable **PDF report**.
- **Deployment.** Dockerfiles + `docker-compose.yml` for a one-command stack.

## End-to-end workflow

```
Upload CT → Classify (stone/non-stone) → Segment stone (U-Net)
          → Extract features → Compute KSCI → PDF report
```

## Repository layout

```
DeepStone/
├── config/config.yaml            # all phase settings (4–8 added)
├── docs/
│   ├── phase1/                   # research deliverables
│   └── phase4_8/                 # PRD, SRS, IEEE sections, architecture
├── scripts/
│   ├── 01_download_dataset.py    02_prepare_dataset.py    03_preprocess_images.py
│   ├── 04_prepare_binary.py      05_train_classifier.py
│   ├── 06_prepare_segmentation.py 07_train_segmentation.py
│   ├── 08_extract_features_ksci.py
│   └── 09_run_inference.py       # single-image CLI -> JSON + PDF
├── src/deepstone/
│   ├── config.py utils.py preprocessing.py statistics.py
│   ├── datasets.py               # PyTorch datasets (cls + seg)
│   ├── models/{classifier.py, unet.py}
│   ├── features.py               # Phase 6
│   ├── ksci.py                   # Phase 7 (novelty)
│   ├── inference.py              # end-to-end pipeline
│   └── report.py                 # Phase 8 PDF
├── backend/                      # FastAPI app (+ Dockerfile)
├── frontend/                     # React + Vite (+ Dockerfile, nginx.conf)
├── tests/test_smoke.py           # phase 4–8 smoke tests
├── docker-compose.yml
├── requirements.txt
└── run_pipeline.py               # orchestrates phases 2–7
```

## Quick start

### 1. Install
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
# Install a CUDA build of torch for GPU training (see pytorch.org).
```

### 2. Phases 2–3 (classification data)
```bash
python scripts/01_download_dataset.py     # needs Kaggle API token
python scripts/02_prepare_dataset.py
python scripts/03_preprocess_images.py
```

### 3. Phase 4 — binary classification
```bash
python scripts/04_prepare_binary.py       # normal/cyst/tumor -> non_stone; stone -> stone
python scripts/05_train_classifier.py     # -> outputs/models/classifier/best_model.pt
```

### 4. Phase 5 — segmentation
Extract the stone-mask archive so you have `data/segmentation/raw/image/` and
`data/segmentation/raw/label/`:
```bash
mkdir -p data/segmentation/raw
unzip archive.zip -d data/segmentation/raw   # yields raw/data/image, raw/data/label
# If nested under data/, point config.segmentation.source_dir at it, or move:
#   mv data/segmentation/raw/data/* data/segmentation/raw/
python scripts/06_prepare_segmentation.py
python scripts/07_train_segmentation.py   # -> outputs/models/segmentation/best_model.pt
```

### 5. Phases 6–7 — features + KSCI
```bash
python scripts/08_extract_features_ksci.py            # ground-truth masks
python scripts/08_extract_features_ksci.py --predicted # trained U-Net masks
```

### 6. Phase 8 — inference, API, web app
```bash
# Single image, CLI:
python scripts/09_run_inference.py path/to/ct.png     # writes JSON + PDF to outputs/reports

# API:
cd backend && bash run.sh                              # http://localhost:8000/docs

# Web app (dev):
cd frontend && npm install && npm run dev             # http://localhost:5173

# Full stack via Docker:
docker compose up --build                              # web :8080, api :8000
```

### One-shot orchestration
```bash
python run_pipeline.py                 # phases 2–7 in order
python run_pipeline.py --from 04       # start at Phase 4
python run_pipeline.py --only 06 07    # just segmentation
```

## Datasets

- **Classification:** [CT Kidney Dataset — Normal/Cyst/Tumor/Stone](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone) (~12,446 images).
- **Segmentation:** an image/mask stone dataset (`image/` + `label/` `.tif` pairs;
  the uploaded archive, 838 pairs, 512×512). Masks are binarised (any non-zero
  pixel = stone).

## Testing
```bash
python tests/test_smoke.py             # or: python -m pytest tests/ -q
```
Torch-dependent tests are skipped automatically if torch isn't installed.

## Disclaimer
Research and educational tool for quantitative assessment. **Not** a validated
clinical device; all findings must be confirmed by a qualified radiologist.
Respect the licences of any datasets you use.
