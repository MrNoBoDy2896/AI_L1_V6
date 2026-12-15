"""Evaluate one or more saved classifiers on the held-out test split."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import efficientnet_b0

from data.dataset import make_loader
from models.efficientnet_custom import EfficientNetB0
from utils.metrics import classification_metrics


CSV_FIELDS = [
    "mode", "accuracy", "precision_macro", "recall_macro", "f1_macro",
    "precision_weighted", "recall_weighted", "f1_weighted", "test_samples",
    "classes", "class_precision", "class_recall", "class_f1",
    "class_support", "confusion_matrix",
]


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint["class_names"]
    mode = checkpoint["mode"]
    if mode.startswith("pretrained_"):
        model = efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, len(class_names)
        )
    elif mode == "scratch_adam":
        model = EfficientNetB0(len(class_names))
    else:
        raise ValueError(f"Unsupported checkpoint mode: {mode}")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model, class_names, mode


def collect_predictions(model, loader, device):
    model.eval()
    targets, predictions = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    return np.asarray(targets), np.asarray(predictions)


def save_confusion_matrix(metrics, class_names, mode):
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
    path = Path("plots") / f"{mode}_confusion_matrix.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def save_examples(loader, targets, predictions, class_names, mode, limit):
    samples = loader.dataset.samples
    correct = [
        index for index, (target, prediction) in enumerate(zip(targets, predictions))
        if target == prediction
    ][:limit]
    incorrect = [
        index for index, (target, prediction) in enumerate(zip(targets, predictions))
        if target != prediction
    ][:limit]

    print("Correctly classified examples:")
    for index in correct:
        path, target = samples[index]
        print(f"  {path}: true={class_names[target]}, predicted={class_names[predictions[index]]}")
    print("Misclassified examples:")
    for index in incorrect:
        path, target = samples[index]
        print(f"  {path}: true={class_names[target]}, predicted={class_names[predictions[index]]}")
    if not incorrect:
        print("  None.")

    columns = max(1, limit)
    figure, axes = plt.subplots(
        2, columns, figsize=(3 * columns, 6), squeeze=False
    )
    for row, indices, title in (
        (0, correct, "Correct"), (1, incorrect, "Misclassified")
    ):
        figure.text(0.01, 0.75 - row * 0.5, title, rotation=90, va="center")
        for column, axis in enumerate(axes[row]):
            axis.axis("off")
            if column >= len(indices):
                continue
            index = indices[column]
            path, target = samples[index]
            with Image.open(path) as image:
                axis.imshow(image.convert("RGB"))
            axis.set_title(
                f"True: {class_names[target]}\n"
                f"Pred: {class_names[predictions[index]]}",
                fontsize=8,
            )
    figure.tight_layout(rect=(0.04, 0, 1, 1))
    path = Path("plots") / f"{mode}_examples.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_metrics(output, mode, metrics, sample_count):
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if output.exists():
        with output.open(newline="", encoding="utf-8") as file:
            existing = {
                row["mode"]: row for row in csv.DictReader(file)
                if row.get("mode")
            }
    row = {
        "mode": mode,
        **{key: metrics[key] for key in (
            "accuracy", "precision_macro", "recall_macro", "f1_macro",
            "precision_weighted", "recall_weighted", "f1_weighted",
        )},
        "test_samples": sample_count,
        **{
            key: json.dumps(metrics[key], ensure_ascii=False)
            for key in (
                "classes", "class_precision", "class_recall", "class_f1",
                "class_support", "confusion_matrix",
            )
        },
    }
    existing[mode] = row
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(existing.values())


def evaluate(checkpoint_path, args, device):
    model, class_names, mode = load_model(checkpoint_path, device)
    loader = make_loader(
        args.data_dir / "test", args.batch_size, num_workers=args.num_workers
    )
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

    matrix_path = save_confusion_matrix(metrics, class_names, mode)
    examples_path = save_examples(
        loader, targets, predictions, class_names, mode, args.examples
    )
    write_metrics(args.output, mode, metrics, len(targets))
    print(f"Confusion matrix: {matrix_path}")
    print(f"Classification examples: {examples_path}")
    print(f"Metrics CSV: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, action="append", required=True,
        help="Checkpoint to evaluate; repeat this option to evaluate several.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/split"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/test_metrics.csv"))
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0 or args.examples < 1:
        parser.error(
            "--batch-size and --examples must be positive; "
            "--num-workers must be non-negative."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for checkpoint_path in args.checkpoint:
        evaluate(checkpoint_path, args, device)


if __name__ == "__main__":
    main()
