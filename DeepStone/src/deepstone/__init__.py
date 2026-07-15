"""DeepStone core library.

Submodules:
    config         config.yaml loader
    utils          IO / validation helpers
    preprocessing  image preprocessing + augmentation
    statistics     dataset statistics & plots
    datasets       PyTorch datasets (classification + segmentation)
    models         classifier backbones + U-Net
    features       Phase 6 quantitative feature extraction (mask -> metrics)
    ksci           Phase 7 Kidney Stone Complexity Index (the novelty)
    inference      end-to-end pipeline used by CLI + API
    report         PDF report generator
"""

__version__ = "0.2.0"
