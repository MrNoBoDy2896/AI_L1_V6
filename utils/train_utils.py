"""Training loop, early stopping, history persistence, and learning curves."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.bad_epochs = 0

    def step(self, loss: float) -> bool:
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def train_model(model, train_loader, val_loader, optimizer, criterion, device,
                epochs, patience, checkpoint_path, class_names, mode,
                scheduler=None):
    stopper = EarlyStopping(patience=patience)
    history = {"train_loss": [], "train_accuracy": [],
               "val_loss": [], "val_accuracy": []}
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_count = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            count = labels.size(0)
            train_loss += loss.item() * count
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_count += count

        model.eval()
        val_loss, val_correct, val_count = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                count = labels.size(0)
                val_loss += criterion(logits, labels).item() * count
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_count += count

        epoch_values = {
            "train_loss": train_loss / train_count,
            "train_accuracy": train_correct / train_count,
            "val_loss": val_loss / val_count,
            "val_accuracy": val_correct / val_count,
        }
        for key, value in epoch_values.items():
            history[key].append(value)
        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"train loss {epoch_values['train_loss']:.4f}, "
            f"val loss {epoch_values['val_loss']:.4f}, "
            f"val accuracy {epoch_values['val_accuracy']:.4f}"
        )
        if scheduler is not None:
            scheduler.step()

        val_loss = val_loss / val_count
        improved = val_loss < stopper.best_loss - stopper.min_delta
        should_stop = stopper.step(val_loss)
        if improved:
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": list(class_names),
                "mode": mode,
            }, checkpoint_path)
        elif should_stop:
            print("Early stopping.")
            break

    return history


def save_history(history, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)


def save_curves(history, path, title):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[1].plot(epochs, history["train_accuracy"], label="Train")
    axes[1].plot(epochs, history["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
        axis.grid(True, alpha=0.3)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_model_structure(model, path, title):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = str(model)
    path.with_suffix(".txt").write_text(text, encoding="utf-8")

    classifier = getattr(model, "classifier", None)
    if isinstance(classifier, torch.nn.Sequential):
        num_outputs = classifier[-1].out_features
    elif classifier is not None:
        num_outputs = classifier.out_features
    else:
        num_outputs = "unknown"

    figure, axis = plt.subplots(figsize=(12, 4))
    blocks = [
        ("Input", "224 x 224 x 3"),
        ("Stem", "112 x 112 x 32"),
        ("MBConv 1", "112 x 112 x 16"),
        ("MBConv 2-3", "56 x 56 x 24"),
        ("MBConv 4-5", "28 x 28 x 40"),
        ("MBConv 6-8", "14 x 14 x 80"),
        ("MBConv 9-11", "14 x 14 x 112"),
        ("MBConv 12-15", "7 x 7 x 192"),
        ("MBConv 16", "7 x 7 x 320"),
        ("Head", "7 x 7 x 1280"),
        ("Pool", "1280"),
        ("Classifier", str(num_outputs)),
    ]
    positions = range(len(blocks))
    axis.axis("off")
    for index, (name, shape) in enumerate(blocks):
        axis.add_patch(plt.Rectangle(
            (index - 0.38, 0.25), 0.76, 0.5,
            facecolor="#8DB4D6", edgecolor="#1F4E79",
        ))
        axis.text(index, 0.62, name, ha="center", va="center", fontsize=8)
        axis.text(index, 0.38, shape, ha="center", va="center", fontsize=7)
        if index < len(blocks) - 1:
            axis.annotate(
                "", xy=(index + 0.62, 0.5), xytext=(index + 0.38, 0.5),
                arrowprops={"arrowstyle": "->", "color": "#333333"},
            )
    axis.set_xlim(-0.5, len(blocks) - 0.5)
    axis.set_ylim(0, 1)
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
