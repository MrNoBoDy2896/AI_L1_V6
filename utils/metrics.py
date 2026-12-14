"""Classification metrics shared by training and evaluation."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support,
)


def classification_metrics(y_true, y_pred, class_names):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))),
        average="macro", zero_division=0,
    )
    precision_weighted, recall_weighted, f1_weighted, support = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(len(class_names))),
            average="weighted", zero_division=0,
        )
    )
    class_precision, class_recall, class_f1, class_support = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(len(class_names))),
            average=None, zero_division=0,
        )
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "class_precision": class_precision.tolist(),
        "class_recall": class_recall.tolist(),
        "class_f1": class_f1.tolist(),
        "class_support": class_support.tolist(),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(class_names)))
        ).tolist(),
        "classes": list(class_names),
    }


def collect_predictions(model, loader, device):
    import torch

    model.eval()
    targets, predictions = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    return np.asarray(targets), np.asarray(predictions)
