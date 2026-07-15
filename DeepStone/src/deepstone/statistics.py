"""Dataset statistics and visualization."""

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def compute_class_counts(root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for class_dir in sorted(root.iterdir()):
        if class_dir.is_dir():
            n = sum(1 for f in class_dir.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"})
            counts[class_dir.name] = n
    return counts


def plot_class_distribution(counts: dict[str, int], output_path: Path, title: str = "Class Distribution") -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    classes = list(counts.keys())
    values = list(counts.values())
    sns.barplot(x=classes, y=values, hue=classes, ax=ax, palette="viridis", legend=False)
    ax.set_title(title)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    for i, v in enumerate(values):
        ax.text(i, v + max(values) * 0.01, str(v), ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def generate_statistics_report(
    split_counts: dict[str, dict[str, int]],
    output_dir: Path,
    extra: dict | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {"splits": split_counts, "totals": {}}
    for split, counts in split_counts.items():
        report["totals"][split] = sum(counts.values())

    if extra:
        report.update(extra)

    json_path = output_dir / "dataset_statistics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Combined bar chart
    all_classes = sorted({c for counts in split_counts.values() for c in counts})
    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(all_classes))
    width = 0.25
    for i, (split, counts) in enumerate(split_counts.items()):
        vals = [counts.get(c, 0) for c in all_classes]
        ax.bar([xi + i * width for xi in x], vals, width, label=split)
    ax.set_xticks([xi + width for xi in x])
    ax.set_xticklabels(all_classes)
    ax.set_title("Dataset Split Class Distribution")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "split_distribution.png", dpi=150)
    plt.close()

    return json_path
