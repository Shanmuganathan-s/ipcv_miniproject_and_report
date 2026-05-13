import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from .config import DATASET_SUMMARY_PATH, OUTPUTS_DIR, TEST_DIR, TRAIN_DIR
from .dataset import VALID_SUFFIXES, summarize_dataset
from .utils import ensure_directories


def copy_split(destination: Path, image_paths: List[Path]) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for image_path in image_paths:
        shutil.copy2(image_path, destination / image_path.name)


def reset_class_directory(directory: Path) -> None:
    def handle_remove_readonly(func, path, exc_info):
        os.chmod(path, 0o666)
        func(path)

    if directory.exists():
        try:
            shutil.rmtree(directory, onerror=handle_remove_readonly)
        except PermissionError:
            print(
                f"Warning: could not fully clear {directory}. Existing files may remain if names differ."
            )
    directory.mkdir(parents=True, exist_ok=True)


def normalize_source_layout(source_dir: Path) -> Dict[str, List[Path]]:
    grouped: Dict[str, List[Path]] = defaultdict(list)

    direct_class_dirs = sorted([path for path in source_dir.iterdir() if path.is_dir()])
    if direct_class_dirs:
        for class_dir in direct_class_dirs:
            files = [path for path in class_dir.rglob("*") if path.is_file() and path.suffix.lower() in VALID_SUFFIXES]
            if files:
                grouped[class_dir.name].extend(sorted(files))

    return dict(grouped)


def prepare_dataset(source_dir: Path, test_size: float = 0.2, seed: int = 42) -> None:
    source_dir = source_dir.resolve()
    train_dir = TRAIN_DIR.resolve()
    test_dir = TEST_DIR.resolve()

    if not source_dir.exists():
        raise FileNotFoundError(f"Source dataset not found: {source_dir}")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1.")
    if source_dir == train_dir or source_dir == test_dir:
        raise ValueError(
            "Source dataset must be separate from data/raw/train and data/raw/test. "
            "Place the unsplit dataset under data/raw/source."
        )

    random.seed(seed)
    ensure_directories([TRAIN_DIR, TEST_DIR, OUTPUTS_DIR])

    grouped_images = normalize_source_layout(source_dir)
    if not grouped_images:
        raise ValueError("No class subfolders found in source dataset.")

    for class_name, image_paths in grouped_images.items():
        if len(image_paths) < 2:
            print(f"Skipping class '{class_name}' because it has fewer than 2 images.")
            continue

        shuffled = image_paths[:]
        random.shuffle(shuffled)
        split_index = max(1, int(len(shuffled) * (1 - test_size)))
        train_images = shuffled[:split_index]
        test_images = shuffled[split_index:]

        reset_class_directory(TRAIN_DIR / class_name)
        reset_class_directory(TEST_DIR / class_name)
        copy_split(TRAIN_DIR / class_name, train_images)
        copy_split(TEST_DIR / class_name, test_images)

        print(
            f"{class_name}: copied {len(train_images)} train images and {len(test_images)} test images."
        )

    dataset_summary = {
        "source": summarize_dataset(source_dir),
        "train": summarize_dataset(TRAIN_DIR),
        "test": summarize_dataset(TEST_DIR),
    }
    with open(DATASET_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset_summary, f, indent=2)


def main(source: str, test_size: float = 0.2, seed: int = 42) -> None:
    prepare_dataset(Path(source), test_size=test_size, seed=seed)
    print(f"Prepared dataset under: {TRAIN_DIR} and {TEST_DIR}")
