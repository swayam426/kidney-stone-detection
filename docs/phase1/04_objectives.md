# Project Objectives

## Primary Objectives

1. **Automated Detection:** Build a deep learning pipeline to detect and classify kidney stones in CT images with high accuracy.

2. **Quantitative Assessment:** Develop the **Kidney Stone Complexity Index (KSCI)** — a composite score quantifying stone severity based on size, shape, density, and spatial features.

3. **Reproducible Pipeline:** Deliver an end-to-end, documented workflow from Kaggle dataset download through preprocessing.

4. **Research Output:** Produce materials suitable for capstone submission, journal publication, and patent filing.

## Specific Objectives (Phases 1–3)

### Phase 1 — Research & Problem Definition
- [x] Problem statement documented
- [x] Literature survey (20+ sources)
- [x] Research gap identified
- [x] KSCI novelty defined
- [x] Objectives finalized

### Phase 2 — Dataset Collection & Preparation
- [ ] Download CT Kidney dataset from Kaggle
- [ ] Remove corrupted/duplicate images
- [ ] Standardize formats (PNG)
- [ ] Stratified train/val/test split (70/15/15)
- [ ] Generate dataset statistics report

### Phase 3 — Image Preprocessing
- [ ] Resize to 512×512
- [ ] Normalize pixel values to [0, 1]
- [ ] Denoise (Gaussian / bilateral filter)
- [ ] Contrast enhancement (CLAHE)
- [ ] Data augmentation (rotation, flip, brightness, zoom)
- [ ] Export preprocessed dataset

## Expected Outputs

| Deliverable | Format | Location |
|-------------|--------|----------|
| Research documents | Markdown | `docs/phase1/` |
| Clean dataset | PNG folders | `data/processed/` |
| Preprocessed dataset | PNG folders | `data/preprocessed/` |
| Statistics report | JSON + plots | `outputs/statistics/` |
| Pipeline scripts | Python | `scripts/`, `src/deepstone/` |

## Success Criteria

- Dataset successfully downloaded and split with documented class distribution
- Preprocessing pipeline runs without errors on full dataset
- Augmentation produces visually valid variants
- KSCI module computes scores for stone-class images
- All code reproducible via `run_pipeline.py`
