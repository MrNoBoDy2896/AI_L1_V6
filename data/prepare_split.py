"""Create a reproducible, stratified 70/15/15 image-folder split."""

import argparse
import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def prepare_split(source: Path, destination: Path, seed: int = 42) -> None:
    source = source.resolve()
    destination = destination.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source}")
    if destination.exists():
        raise FileExistsError(f"Output directory already exists: {destination}")

    classes = sorted(path for path in source.iterdir() if path.is_dir())
    if len(classes) < 2:
        raise ValueError("Source must contain at least two class subdirectories.")

    files, labels = [], []
    for class_dir in classes:
        class_files = sorted(
            path for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(class_files) < 3:
            raise ValueError(f"Class {class_dir.name!r} needs at least 3 images.")
        files.extend(class_files)
        labels.extend([class_dir.name] * len(class_files))

    train_files, remaining_files, train_labels, remaining_labels = train_test_split(
        files, labels, test_size=0.30, random_state=seed, stratify=labels
    )
    val_files, test_files, val_labels, test_labels = train_test_split(
        remaining_files, remaining_labels, test_size=0.50,
        random_state=seed, stratify=remaining_labels,
    )

    try:
        for split, split_files, split_labels in (
            ("train", train_files, train_labels),
            ("val", val_files, val_labels),
            ("test", test_files, test_labels),
        ):
            for index, (path, label) in enumerate(zip(split_files, split_labels)):
                target_dir = destination / split / label
                target_dir.mkdir(parents=True, exist_ok=True)
                # Unique names avoid collisions when class subfolders contain same filenames.
                shutil.copy2(path, target_dir / f"{index:06d}_{path.name}")
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise

    print(
        f"Created split at {destination}: "
        f"{len(train_files)} train, {len(val_files)} val, {len(test_files)} test images."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Folder with one subdirectory per class.")
    parser.add_argument("--output", type=Path, default=Path("data/split"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_split(args.source, args.output, args.seed)


if __name__ == "__main__":
    main()
