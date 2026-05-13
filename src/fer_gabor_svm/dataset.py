from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import joblib
import numpy as np

from .config import CACHE_DIR, FEATURE_VERSION, IMAGE_SIZE


VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    return cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def discover_class_names(dataset_dir: Path) -> List[str]:
    if not dataset_dir.exists():
        return []
    return sorted([item.name for item in dataset_dir.iterdir() if item.is_dir()])


def summarize_dataset(dataset_dir: Path) -> Dict[str, object]:
    class_names = discover_class_names(dataset_dir)
    class_counts: Dict[str, int] = {}
    total_images = 0

    for class_name in class_names:
        class_dir = dataset_dir / class_name
        count = len([path for path in class_dir.iterdir() if path.suffix.lower() in VALID_SUFFIXES])
        class_counts[class_name] = count
        total_images += count

    return {
        "path": str(dataset_dir),
        "class_names": class_names,
        "class_counts": class_counts,
        "num_classes": len(class_names),
        "total_images": total_images,
    }


def load_dataset(dataset_dir: Path, filters: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    from .features import extract_gabor_features

    class_names = discover_class_names(dataset_dir)
    if not class_names:
        raise ValueError(f"No class folders found in {dataset_dir}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{dataset_dir.name}_{FEATURE_VERSION}.joblib"
    if cache_path.exists():
        cached = joblib.load(cache_path)
        if cached.get("class_names") == class_names:
            return cached["X"], cached["y"], cached["class_names"]

    features = []
    labels = []

    for class_index, class_name in enumerate(class_names):
        class_dir = dataset_dir / class_name
        image_paths = sorted(
            [path for path in class_dir.iterdir() if path.suffix.lower() in VALID_SUFFIXES]
        )

        for image_path in image_paths:
            try:
                image = load_image(image_path)
                feature_vector = extract_gabor_features(image, filters)
                features.append(feature_vector)
                labels.append(class_index)
            except ValueError:
                continue

    if not features:
        raise ValueError(f"No valid images found in {dataset_dir}")

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    joblib.dump({"X": X, "y": y, "class_names": class_names}, cache_path)

    return (X, y, class_names)
