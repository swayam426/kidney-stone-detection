#!/usr/bin/env python3
"""
Phase 4 — Step 2: Train the binary Stone vs Non-Stone classifier.

Trains a transfer-learning CNN on data/binary/processed/{train,val} and
evaluates on test. Saves the best checkpoint, a metrics JSON, and a
confusion-matrix plot.
"""

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deepstone.config import PROJECT_ROOT as ROOT, load_config
from deepstone.utils import ensure_dir, save_json


def resolve(rel: str) -> Path:
    return ROOT / rel


def main() -> None:
    import torch
    from torch.utils.data import DataLoader
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, roc_auc_score)

    from deepstone.datasets import ClassificationDataset
    from deepstone.models import build_classifier

    cfg = load_config()
    c = cfg["classification"]
    classes = c["binary_classes"]
    data_dir = resolve(c["binary_processed_dir"])
    ckpt_dir = ensure_dir(resolve(c["checkpoint_dir"]))
    stats_dir = ensure_dir(resolve(cfg["dataset"]["stats_dir"]))

    if not (data_dir / "train").exists():
        print("Binary dataset not found. Run: python scripts/04_prepare_binary.py")
        raise SystemExit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    input_size = tuple(c["input_size"])
    train_ds = ClassificationDataset(data_dir / "train", classes, input_size, train=True)
    val_ds = ClassificationDataset(data_dir / "val", classes, input_size)
    test_ds = ClassificationDataset(data_dir / "test", classes, input_size)
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    print(f"train class counts: {train_ds.class_counts()}")

    train_dl = DataLoader(train_ds, batch_size=c["batch_size"], shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=c["batch_size"], num_workers=2)
    test_dl = DataLoader(test_ds, batch_size=c["batch_size"], num_workers=2)

    model = build_classifier(c["backbone"], c["num_classes"], c["pretrained"]).to(device)

    # Class weights to counter imbalance (stone is the minority class)
    weights = _resolve_class_weights(c, train_ds.class_counts(), classes, device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"],
                                  weight_decay=c["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)

    best_val = 0.0
    patience = c["early_stopping_patience"]
    bad_epochs = 0
    history = []

    for epoch in range(1, c["epochs"] + 1):
        model.train()
        running = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_ds)

        val_acc, _, _, _ = _evaluate(model, val_dl, device)
        scheduler.step(1 - val_acc)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
        print(f"epoch {epoch:02d}  train_loss={train_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            bad_epochs = 0
            torch.save({"model_state": model.state_dict(),
                        "backbone": c["backbone"],
                        "classes": classes,
                        "input_size": input_size}, ckpt_dir / "best_model.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # ---- Test evaluation with the best checkpoint ----
    ckpt = torch.load(ckpt_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    acc, y_true, y_pred, y_prob = _evaluate(model, test_dl, device)

    report = classification_report(y_true, y_pred, target_names=classes,
                                   output_dict=True, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = None
    cm = confusion_matrix(y_true, y_pred).tolist()

    metrics = {"test_accuracy": acc, "roc_auc": auc, "confusion_matrix": cm,
               "classes": classes, "report": report, "history": history,
               "best_val_acc": best_val}
    save_json(metrics, stats_dir / "classifier_metrics.json")
    _plot_confusion(cm, classes, stats_dir / "classifier_confusion_matrix.png")

    print(f"\nTest accuracy: {acc:.4f}  ROC-AUC: {auc}")
    print(f"Checkpoint: {ckpt_dir / 'best_model.pt'}")
    print(f"Metrics: {stats_dir / 'classifier_metrics.json'}")


def _resolve_class_weights(c, counts, classes, device):
    import torch
    mode = c.get("class_weights", "auto")
    if mode == "none":
        return None
    if isinstance(mode, (list, tuple)):
        return torch.tensor([float(x) for x in mode], device=device)
    # auto: inverse-frequency
    total = sum(counts.values()) or 1
    w = [total / (len(classes) * max(counts.get(cl, 1), 1)) for cl in classes]
    return torch.tensor(w, dtype=torch.float32, device=device)


def _evaluate(model, loader, device):
    import torch
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            prob = torch.softmax(logits, dim=1)[:, 1]
            pred = logits.argmax(dim=1).cpu().numpy()
            y_true.extend(y.numpy().tolist())
            y_pred.extend(pred.tolist())
            y_prob.extend(prob.cpu().numpy().tolist())
    from sklearn.metrics import accuracy_score
    return accuracy_score(y_true, y_pred), y_true, y_pred, y_prob


def _plot_confusion(cm, classes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Classifier Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


if __name__ == "__main__":
    main()
