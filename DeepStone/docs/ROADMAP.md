# DeepStone — Phase 1–3 Development Roadmap

## Phase 1: Research & Problem Definition (Week 1) ✅

**Goal:** Understand the problem, identify research gaps, define novelty (KSCI).

| Task | Deliverable |
|------|-------------|
| Study kidney stone diagnosis via CT | `docs/phase1/01_problem_statement.md` |
| Review 20–30 research papers | `docs/phase1/02_literature_survey.md` |
| Identify limitations | `docs/phase1/03_research_gap.md` |
| Define KSCI novelty | `docs/phase1/05_novelty_statement.md` |
| Finalize objectives | `docs/phase1/04_objectives.md` |

---

## Phase 2: Dataset Collection & Preparation (Week 2)

**Goal:** Collect and organize CT image datasets from Kaggle.

**Dataset:** [CT Kidney Dataset](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone)

| Task | Script / Output |
|------|-----------------|
| Download from Kaggle | `scripts/01_download_dataset.py` → `data/raw/` |
| Remove corrupted/duplicates | `scripts/02_prepare_dataset.py` |
| Standardize to PNG | `scripts/02_prepare_dataset.py` |
| Train/Val/Test split (70/15/15) | `data/processed/{train,val,test}/{class}/` |
| Dataset statistics | `outputs/statistics/dataset_statistics.json` |

**Run:**
```bash
python scripts/01_download_dataset.py
python scripts/02_prepare_dataset.py
```

---

## Phase 3: Image Preprocessing (Week 3)

**Goal:** Improve image quality before model training.

| Task | Implementation |
|------|----------------|
| Resize 512×512 | `src/deepstone/preprocessing.py` |
| Normalize pixels [0,1] | `preprocess_image()` |
| Denoise (Gaussian) | `denoise_image()` |
| Contrast enhancement (CLAHE) | `enhance_contrast()` |
| Augmentation | Albumentations in `03_preprocess_images.py` |
| KSCI computation (stone class) | `src/deepstone/ksci.py` |

**Augmentation:** rotation, horizontal/vertical flip, brightness, zoom

**Run:**
```bash
python scripts/03_preprocess_images.py
```

**Output:** `data/preprocessed/`

---

## Upcoming Phases (Not Included Yet)

- **Phase 4:** Model training (CNN / transfer learning)
- **Phase 5:** Evaluation & KSCI validation
- **Phase 6:** Web demo / deployment
- **Phase 7:** Paper & patent documentation
