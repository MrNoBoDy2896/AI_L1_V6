"""Create a reproducible, stratified 70/15/15 image-folder split."""

import argparse
import hashlib
import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remove_duplicate_images(files, labels):
    first_by_hash = {}
    unique_files = []
    unique_labels = []
    duplicate_files = []
    for path, label in zip(files, labels):
        digest = file_hash(path)
        if digest in first_by_hash:
            duplicate_files.append((path, first_by_hash[digest]))
        else:
            first_by_hash[digest] = path
            unique_files.append(path)
            unique_labels.append(label)
    return unique_files, unique_labels, duplicate_files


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

    files, labels, duplicates = remove_duplicate_images(files, labels)
    print(
        f"Removed {len(duplicates)} duplicate images; "
        f"{len(files)} unique images remain."
    )
    for class_dir in classes:
        unique_count = sum(label == class_dir.name for label in labels)
        if unique_count < 3:
            raise ValueError(
                f"Class {class_dir.name!r} has only {unique_count} unique images."
            )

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

        split_hashes = {}
        for split in ("train", "val", "test"):
            split_hashes[split] = {
                file_hash(path)
                for path in (destination / split).rglob("*")
                if path.is_file()
            }
        for left, right in (
            ("train", "val"), ("train", "test"), ("val", "test")
        ):
            overlap = split_hashes[left].intersection(split_hashes[right])
            if overlap:
                raise RuntimeError(
                    f"Duplicate images found across {left} and {right}: "
                    f"{len(overlap)}"
                )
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
