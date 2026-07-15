"""
Smoke tests for DeepStone Phases 4-8.

Run:  python -m pytest tests/ -q      (or just: python tests/test_smoke.py)

They validate module logic on tiny synthetic data. Torch-dependent tests are
skipped automatically if torch/torchvision are not installed.
"""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def _synthetic_mask(size=128):
    """A 128x128 image with two bright blobs and its mask."""
    import cv2
    img = np.zeros((size, size), np.uint8)
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(img, (60, 64), 12, 220, -1)     # large central stone
    cv2.circle(mask, (60, 64), 12, 1, -1)
    cv2.circle(img, (100, 30), 5, 200, -1)      # small peripheral stone
    cv2.circle(mask, (100, 30), 5, 1, -1)
    return img, mask


def test_feature_extraction():
    from deepstone.features import extract_features
    img, mask = _synthetic_mask()
    m = extract_features(mask, img, pixel_spacing_mm=0.7, slice_thickness_mm=3.0)
    assert m.stone_count == 2, m.stone_count
    assert m.largest_diameter_mm > 0
    assert m.total_area_mm2 > 0
    assert m.stones[0].area_px >= m.stones[1].area_px  # sorted desc
    print("OK feature_extraction:", m.stone_count, "stones, largest",
          m.largest_diameter_mm, "mm")


def test_ksci_range_and_grade():
    from deepstone.features import extract_features
    from deepstone.ksci import compute_ksci
    img, mask = _synthetic_mask()
    m = extract_features(mask, img)
    k = compute_ksci(m)
    assert 0 <= k.score <= 100
    assert k.grade in {"Low", "Moderate", "High"}
    # empty mask -> zero score
    empty = extract_features(np.zeros((128, 128), np.uint8))
    k0 = compute_ksci(empty)
    assert k0.score == 0 and k0.grade == "None"
    print("OK ksci:", k.score, k.grade)


def test_ksci_monotonic_size():
    """Bigger stone -> higher size component."""
    import cv2
    from deepstone.features import extract_features
    from deepstone.ksci import compute_ksci
    scores = []
    for r in (6, 14, 24):
        mask = np.zeros((256, 256), np.uint8)
        cv2.circle(mask, (128, 128), r, 1, -1)
        scores.append(compute_ksci(extract_features(mask)).size_component)
    assert scores[0] <= scores[1] <= scores[2], scores
    print("OK ksci size monotonic:", scores)


def test_report_generation(tmp_path=None):
    from deepstone.features import extract_features
    from deepstone.ksci import compute_ksci
    from deepstone.report import generate_report
    out = (Path(tmp_path) if tmp_path else REPO / "outputs" / "reports") / "smoke_report.pdf"
    img, mask = _synthetic_mask()
    m = extract_features(mask, img)
    k = compute_ksci(m)
    result = {"classification": {"label": "stone", "available": True,
                                 "probabilities": {"non_stone": 0.1, "stone": 0.9}},
              "measurements": m.to_dict(), "ksci": k.to_dict()}
    path = generate_report(result, out, ct_image=img, case_id="SMOKE-1")
    assert path.exists() and path.stat().st_size > 800
    print("OK report:", path, path.stat().st_size, "bytes")


def test_binary_remap():
    from importlib.machinery import SourceFileLoader
    mod = SourceFileLoader("prep_bin",
                           str(REPO / "scripts" / "04_prepare_binary.py")).load_module()
    ns = {"normal", "cyst", "tumor"}
    assert mod.remap_label("stone", ns, "stone") == "stone"
    assert mod.remap_label("Tumor", ns, "stone") == "non_stone"
    assert mod.remap_label("cyst", ns, "stone") == "non_stone"
    assert mod.remap_label("bogus", ns, "stone") is None
    print("OK binary_remap")


def test_torch_models():
    try:
        import torch
        from deepstone.models.unet import UNet, bce_dice_loss, dice_score
        from deepstone.models import build_classifier
    except Exception as e:
        print("SKIP torch tests:", e)
        return
    # U-Net forward + loss on odd-ish size
    net = UNet(in_channels=1, out_channels=1, base_channels=8)
    x = torch.rand(2, 1, 96, 96)
    y = (torch.rand(2, 1, 96, 96) > 0.5).float()
    out = net(x)
    assert out.shape == (2, 1, 96, 96), out.shape
    loss = bce_dice_loss(out, y)
    assert loss.item() >= 0
    d = dice_score(out, y)
    assert 0 <= d.item() <= 1
    # Classifier (no pretrained download)
    clf = build_classifier("resnet18", num_classes=2, pretrained=False)
    logits = clf(torch.rand(2, 3, 64, 64))
    assert logits.shape == (2, 2), logits.shape
    print("OK torch models: unet loss", round(loss.item(), 3),
          "clf logits", tuple(logits.shape))


def test_datasets_import():
    # Import should not require torch at module load time
    import deepstone.datasets as d
    assert hasattr(d, "ClassificationDataset") and hasattr(d, "SegmentationDataset")
    print("OK datasets import")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
        except Exception as e:  # noqa
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} tests passed")
    sys.exit(1 if failed else 0)
