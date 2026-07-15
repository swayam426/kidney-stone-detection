# DeepStone: AI-Based Kidney Stone Detection and Quantitative Assessment

Deep learning and image processing pipeline for kidney stone detection, classification, and quantitative assessment using CT imaging.

## Project Phases

| Phase | Focus | Status |
|-------|-------|--------|
| 1 | Research & Problem Definition | Complete (docs in `docs/phase1/`) |
| 2 | Dataset Collection & Preparation | Scripts ready (`scripts/01_download_dataset.py`, `scripts/02_prepare_dataset.py`) |
| 3 | Image Preprocessing | Scripts ready (`scripts/03_preprocess_images.py`) |

## Dataset (Kaggle)

Primary dataset: **[CT Kidney Dataset: Normal-Cyst-Tumor and Stone](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone)**

- ~12,446 CT images across 4 classes (Normal, Cyst, Tumor, **Stone**)
- Includes `kidneyData.csv` with labels and file paths

Optional detection dataset (Phase 4+): [Kidney Stone Images with Bounding Box Annotations](https://www.kaggle.com/datasets/safurahajiheidari/kidney-stone-images)

## Quick Start

### 1. Setup

```bash
cd DeepStone
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Kaggle API credentials

1. Create API token at https://www.kaggle.com/settings → **Create New Token**
2. Save `kaggle.json` to `%USERPROFILE%\.kaggle\kaggle.json`

### 3. Run pipeline (Phases 2–3)

```bash
python scripts/01_download_dataset.py
python scripts/02_prepare_dataset.py
python scripts/03_preprocess_images.py
```

Or run everything:

```bash
python run_pipeline.py
```

## Folder Structure

```
DeepStone/
├── config/
│   └── config.yaml
├── docs/phase1/              # Research deliverables
├── scripts/                  # Pipeline scripts
├── src/deepstone/            # Core library
├── data/
│   ├── raw/                  # Downloaded Kaggle data
│   ├── processed/            # Cleaned & split dataset
│   └── preprocessed/         # Augmented, normalized images
├── outputs/
│   └── statistics/           # Dataset reports
├── notebooks/                # Exploratory notebooks
├── requirements.txt
└── run_pipeline.py
```

## Novelty: Kidney Stone Complexity Index (KSCI)

KSCI is a proposed quantitative metric combining stone size, shape irregularity, density variance, and spatial distribution — implemented in `src/deepstone/ksci.py` (foundation for Phase 4+).

## License

Research and educational use. Respect Kaggle dataset licenses.
