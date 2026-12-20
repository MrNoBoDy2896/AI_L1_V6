"""Train an EfficientNet-B0 image classifier."""

import argparse
import json
import random
from itertools import chain
from pathlib import Path

import torch
import numpy as np
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from data.dataset import make_loader
from models.efficientnet_custom import EfficientNetB0
from utils.train_utils import (
    save_curves, save_history, save_model_structure, train_model,
)


MODES = ("pretrained_adam", "pretrained_nadam", "scratch_adam")


def build_model(mode, num_classes):
    model = EfficientNetB0(num_classes)
    if mode.startswith("pretrained_"):
        pretrained = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        pretrained_state = pretrained.state_dict()
        model_state = model.state_dict()
        pretrained_items = [
            (key, value) for key, value in pretrained_state.items()
            if not key.startswith("classifier.")
        ]
        model_items = [
            (key, value) for key, value in model_state.items()
            if not key.startswith("classifier.")
        ]
        if len(pretrained_items) != len(model_items):
            raise RuntimeError(
                "EfficientNet-B0 pretrained weights do not match the custom model."
            )
        compatible = {}
        for (source_key, source_value), (target_key, target_value) in zip(
            pretrained_items, model_items
        ):
            if source_value.shape == target_value.shape:
                compatible[target_key] = source_value
            else:
                raise RuntimeError(
                    "EfficientNet-B0 pretrained weight shape mismatch: "
                    f"{source_key} and {target_key}"
                )
        model.load_state_dict(compatible, strict=False)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/split"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--scheduler", choices=("none", "cosine"), default="cosine")
    args = parser.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or args.patience < 1
            or args.learning_rate <= 0 or args.weight_decay < 0
            or args.num_workers < 0):
        parser.error(
            "--epochs, --batch-size, and --patience must be positive; "
            "--learning-rate must be positive; --weight-decay and "
            "--num-workers must be non-negative."
        )

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    train_loader = make_loader(
        args.data_dir / "train", args.batch_size, True, args.num_workers
    )
    val_loader = make_loader(
        args.data_dir / "val", args.batch_size, False, args.num_workers
    )
    if train_loader.dataset.classes != val_loader.dataset.classes:
        raise ValueError("Train and validation class folders must match.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.mode, len(train_loader.dataset.classes)).to(device)
    print(model)
    architecture_path = Path("plots") / f"{args.mode}_architecture.png"
    save_model_structure(
        model, architecture_path,
        f"EfficientNet-B0 architecture: {args.mode}",
    )
    optimizer_class = torch.optim.NAdam if args.mode == "pretrained_nadam" else torch.optim.Adam
    if args.mode.startswith("pretrained_"):
        optimizer = optimizer_class(
            [
                {"params": chain(
                    model.stem.parameters(),
                    model.blocks.parameters(),
                    model.head.parameters(),
                ),
                 "lr": args.learning_rate * 0.1},
                {"params": model.classifier.parameters(),
                 "lr": args.learning_rate},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = optimizer_class(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs
        )
        if args.scheduler == "cosine" else None
    )
    history = train_model(
        model, train_loader, val_loader, optimizer, nn.CrossEntropyLoss(),
        device, args.epochs, args.patience,
        Path("checkpoints") / f"{args.mode}.pth",
        train_loader.dataset.classes, args.mode, scheduler,
    )
    save_history(history, Path("results") / f"history_{args.mode}.json")
    curves_path = Path("plots") / f"{args.mode}_curves.png"
    save_curves(history, curves_path, args.mode)
    print(f"Model structure: {architecture_path.with_suffix('.txt')}")
    print(f"Architecture diagram: {architecture_path}")
    print(f"Training curves: {curves_path}")
    config = {
        "variant": 6,
        "architecture": "EfficientNet-B0",
        "mode": args.mode,
        "optimizer": "NAdam" if args.mode == "pretrained_nadam" else "Adam",
        "input_size": [224, 224],
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "backbone_learning_rate": (
            args.learning_rate * 0.1
            if args.mode.startswith("pretrained_") else args.learning_rate
        ),
        "scheduler": args.scheduler,
        "loss": "CrossEntropyLoss",
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "gpu_memory_gib": (
            round(
                torch.cuda.get_device_properties(device).total_memory / 1024**3,
                2,
            )
            if device.type == "cuda" else None
        ),
        "seed": 42,
        "num_classes": len(train_loader.dataset.classes),
        "pretrained": args.mode.startswith("pretrained_"),
    }
    config_path = Path("results") / f"config_{args.mode}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
