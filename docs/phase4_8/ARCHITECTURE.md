# DeepStone — Architecture (Phases 4–8)

## Component diagram
```
              ┌──────────────────────── React (Vite) frontend ───────────────────────┐
              │  upload → Analyze → {overlay, measurements, KSCI} → Download PDF        │
              └───────────────┬───────────────────────────────────────────────────────┘
                              │ HTTP (/api → proxy)
              ┌───────────────▼───────────── FastAPI backend (backend/app/main.py) ────┐
              │  GET /   POST /analyze   POST /report                                    │
              └───────────────┬───────────────────────────────────────────────────────┘
                              │ imports
              ┌───────────────▼──────────── deepstone.inference.DeepStonePipeline ──────┐
              │  classify → segment → extract_features → compute_ksci → (report)         │
              └───┬───────────────┬────────────────┬───────────────┬────────────────────┘
                  │               │                │               │
         models.classifier  models.unet     features.py         ksci.py
         (ResNet/EffNet)    (U-Net)          (Phase 6)           (Phase 7 novelty)
                  │               │
             best_model.pt   best_model.pt   ← produced by scripts/05, scripts/07
```

## Data flow (training)
```
Kaggle 4-class ─(01,02,03)→ data/processed ─(04)→ data/binary/processed ─(05)→ classifier ckpt
stone masks    ─(06 manifest)→ data/segmentation/processed ─(07)→ segmentation ckpt
either mask    ─(08)→ features + KSCI report (CSV/JSON/plots)
```

## Modules
- **config.py** — loads `config.yaml`; `PROJECT_ROOT` anchors all relative paths.
- **datasets.py** — `ClassificationDataset` (ImageFolder-style, 3-ch ImageNet norm)
  and `SegmentationDataset` (image/mask pairs, binarised, paired flips). Torch is
  imported lazily so the module imports without torch installed.
- **models/classifier.py** — `build_classifier(backbone, num_classes, pretrained)`.
- **models/unet.py** — `UNet`, plus `dice_loss`, `bce_dice_loss`, `dice_score`, `iou_score`.
- **features.py** — `extract_features(mask, image, spacing…) → StoneMeasurements`.
- **ksci.py** — `compute_ksci(measurements, cfg) → KSCIResult`; `compute_ksci_from_mask`.
- **inference.py** — `DeepStonePipeline`: lazy/cached model loads, Otsu fallback,
  overlay rendering, full `run()`.
- **report.py** — `generate_report(result, path, overlay, ct_image, …)` (reportlab).

## Key design decisions
1. **Binary detection over 4-class.** Merging non-stone classes matches the
   product goal (detect stones) and improves stone recall under imbalance.
2. **Separate datasets per task.** Classification uses the labelled 4-class set;
   segmentation uses the pixel-mask set — kept independent and config-pointed.
3. **Manifest-based segmentation split.** No pixel copying; fast and lossless.
4. **Lazy torch + graceful fallback.** The library imports and the API boots even
   before training; Otsu masks keep the demo alive.
5. **Config-driven & typed outputs.** Dataclasses (`StoneMeasurements`, `KSCIResult`)
   serialise cleanly to JSON for the API, CLI, and report.
6. **Physical units.** Measurements convert pixels→mm via configurable spacing so
   KSCI size/area anchors are clinically meaningful.

## Deployment
`docker-compose.yml` builds `api` (uvicorn) and `web` (nginx-served build, `/api`
proxied to the API). `./outputs` is volume-mounted so trained checkpoints are
picked up without rebuilding the image.
