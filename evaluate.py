"""Evaluate a saved classifier checkpoint on the held-out test split."""

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torchvision.models import efficientnet_b0
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.dataset import make_loader
from models.efficientnet_custom import EfficientNetB0
from utils.metrics import classification_metrics, collect_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/split"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/test_metrics.csv"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    class_names = checkpoint["class_names"]
    mode = checkpoint["mode"]
    if mode.startswith("pretrained_"):
        model = efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    elif mode == "scratch_adam":
        model = EfficientNetB0(len(class_names))
    else:
        raise ValueError(f"Unsupported checkpoint mode: {mode}")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    loader = make_loader(args.data_dir / "test", args.batch_size, num_workers=args.num_workers)
    if loader.dataset.classes != class_names:
        raise ValueError("Test dataset classes do not match checkpoint classes.")
    targets, predictions = collect_predictions(model, loader, device)
    metrics = classification_metrics(targets, predictions, class_names)
    print(f"Test metrics ({mode}):")
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        print(f"  {key}: {metrics[key]:.4f}")
    print(
        "  weighted precision/recall/f1:"
        f" {metrics['precision_weighted']:.4f}/"
        f"{metrics['recall_weighted']:.4f}/{metrics['f1_weighted']:.4f}"
    )
    print("Per-class metrics:")
    for name, precision, recall, f1, support in zip(
        class_names, metrics["class_precision"], metrics["class_recall"],
        metrics["class_f1"], metrics["class_support"],
    ):
        print(
            f"  {name}: precision={precision:.4f}, recall={recall:.4f}, "
            f"f1={f1:.4f}, support={support}"
        )
    print("Confusion matrix:")
    for row in metrics["confusion_matrix"]:
        print(f"  {row}")

    confusion = np.asarray(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(12, 10))
    image = axis.imshow(confusion, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_title(f"Confusion Matrix: {mode}")
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    step = max(1, len(class_names) // 20)
    ticks = list(range(0, len(class_names), step))
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xticklabels([class_names[index] for index in ticks], rotation=90)
    axis.set_yticklabels([class_names[index] for index in ticks])
    figure.tight_layout()
    matrix_path = Path("plots") / f"{mode}_confusion_matrix.png"
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(matrix_path, dpi=150)
    plt.close(figure)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "mode", "accuracy", "precision_macro", "recall_macro", "f1_macro",
            "precision_weighted", "recall_weighted", "f1_weighted",
            "classes", "class_precision", "class_recall", "class_f1",
            "class_support", "confusion_matrix",
        ])
        writer.writeheader()
        writer.writerow({
            "mode": mode,
            **{key: metrics[key] for key in (
                "accuracy", "precision_macro", "recall_macro", "f1_macro"
            )},
            "precision_weighted": metrics["precision_weighted"],
            "recall_weighted": metrics["recall_weighted"],
            "f1_weighted": metrics["f1_weighted"],
            "classes": metrics["classes"],
            "class_precision": metrics["class_precision"],
            "class_recall": metrics["class_recall"],
            "class_f1": metrics["class_f1"],
            "class_support": metrics["class_support"],
            "confusion_matrix": metrics["confusion_matrix"],
        })


if __name__ == "__main__":
    main()
