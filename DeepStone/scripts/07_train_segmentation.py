#!/usr/bin/env python3
"""
Phase 5 — Step 2: Train the U-Net stone-segmentation model.

Reads data/segmentation/processed/manifest.json, trains a U-Net with a
BCE+Dice loss, tracks Dice/IoU on validation, saves the best checkpoint and
a metrics JSON plus qualitative overlay previews for the test set.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deepstone.config import PROJECT_ROOT as ROOT, load_config
from deepstone.utils import ensure_dir, save_json


def resolve(rel: str) -> Path:
    return ROOT / rel


def load_pairs(manifest, split):
    return [(Path(x["image"]), Path(x["mask"])) for x in manifest["splits"][split]]


def main() -> None:
    import torch
    from torch.utils.data import DataLoader

    from deepstone.datasets import SegmentationDataset
    from deepstone.models.unet import (UNet, bce_dice_loss, dice_loss,
                                        dice_score, iou_score)

    cfg = load_config()
    s = cfg["segmentation"]
    ckpt_dir = ensure_dir(resolve(s["checkpoint_dir"]))
    stats_dir = ensure_dir(resolve(cfg["dataset"]["stats_dir"]))
    manifest_path = resolve(s["processed_dir"]) / "manifest.json"

    if not manifest_path.exists():
        print("Manifest missing. Run: python scripts/06_prepare_segmentation.py")
        raise SystemExit(1)
    manifest = json.loads(manifest_path.read_text())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    input_size = tuple(s["input_size"])
    thr = s["mask_threshold"]

    train_ds = SegmentationDataset(load_pairs(manifest, "train"), input_size, thr, train=True)
    val_ds = SegmentationDataset(load_pairs(manifest, "val"), input_size, thr)
    test_ds = SegmentationDataset(load_pairs(manifest, "test"), input_size, thr)
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    train_dl = DataLoader(train_ds, batch_size=s["batch_size"], shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=s["batch_size"], num_workers=2)
    test_dl = DataLoader(test_ds, batch_size=s["batch_size"], num_workers=2)

    model = UNet(s["in_channels"], 1, s["base_channels"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=s["lr"],
                                  weight_decay=s["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)

    loss_name = s.get("loss", "bce_dice")
    loss_fn = {"bce": torch.nn.functional.binary_cross_entropy_with_logits,
               "dice": dice_loss, "bce_dice": bce_dice_loss}[loss_name]

    best_dice = 0.0
    patience = s["early_stopping_patience"]
    bad_epochs = 0
    history = []

    for epoch in range(1, s["epochs"] + 1):
        model.train()
        running = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_ds)

        vd, vi = _eval_seg(model, val_dl, device, dice_score, iou_score)
        scheduler.step(1 - vd)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_dice": vd, "val_iou": vi})
        print(f"epoch {epoch:02d}  loss={train_loss:.4f}  val_dice={vd:.4f}  val_iou={vi:.4f}")

        if vd > best_dice:
            best_dice = vd
            bad_epochs = 0
            torch.save({"model_state": model.state_dict(),
                        "in_channels": s["in_channels"],
                        "base_channels": s["base_channels"],
                        "input_size": input_size}, ckpt_dir / "best_model.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    ckpt = torch.load(ckpt_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    td, ti = _eval_seg(model, test_dl, device, dice_score, iou_score)
    metrics = {"test_dice": td, "test_iou": ti, "best_val_dice": best_dice,
               "history": history, "loss": loss_name}
    save_json(metrics, stats_dir / "segmentation_metrics.json")
    _save_previews(model, test_ds, device, ensure_dir(stats_dir / "seg_previews"), n=6)

    print(f"\nTest Dice: {td:.4f}  IoU: {ti:.4f}")
    print(f"Checkpoint: {ckpt_dir / 'best_model.pt'}")


def _eval_seg(model, loader, device, dice_score, iou_score):
    import torch
    model.eval()
    dices, ious, n = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            bs = x.size(0)
            dices += dice_score(logits, y).item() * bs
            ious += iou_score(logits, y).item() * bs
            n += bs
    return dices / n, ious / n


def _save_previews(model, dataset, device, out_dir, n=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    model.eval()
    n = min(n, len(dataset))
    for i in range(n):
        x, y = dataset[i]
        with torch.no_grad():
            pred = torch.sigmoid(model(x[None].to(device)))[0, 0].cpu().numpy()
        img = x[0].numpy(); gt = y[0].numpy()
        fig, ax = plt.subplots(1, 3, figsize=(9, 3))
        ax[0].imshow(img, cmap="gray"); ax[0].set_title("CT"); ax[0].axis("off")
        ax[1].imshow(gt, cmap="magma"); ax[1].set_title("Ground truth"); ax[1].axis("off")
        ax[2].imshow(pred > 0.5, cmap="magma"); ax[2].set_title("Prediction"); ax[2].axis("off")
        plt.tight_layout(); plt.savefig(out_dir / f"preview_{i}.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()
