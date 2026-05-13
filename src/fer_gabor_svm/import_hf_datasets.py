from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Optional

from datasets import load_dataset


LABEL_MAP = {
    "anger": "angry",
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "happiness": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "sadness": "sad",
    "surprise": "surprise",
}


def extract_fer2013_label(row: Dict[str, object]) -> str:
    return row["messages"][1]["content"].strip().lower()


def extract_ckplus_label(row: Dict[str, object]) -> str:
    return row["label"].strip().lower()


def export_rows(dataset, label_getter, image_getter, prefix: str, destination: Path, max_per_class: Optional[int]) -> Dict[str, int]:
    counts: Counter = Counter()

    for index, row in enumerate(dataset):
        raw_label = label_getter(row)
        label = LABEL_MAP.get(raw_label)
        if label is None:
            continue

        if max_per_class is not None and counts[label] >= max_per_class:
            continue

        class_dir = destination / label
        class_dir.mkdir(parents=True, exist_ok=True)
        image = image_getter(row)
        file_path = class_dir / f"{prefix}_{index:06d}.png"
        image.save(file_path)
        counts[label] += 1

    return dict(counts)


def import_public_datasets(destination: Path, fer_max_per_class: Optional[int] = 1500) -> Dict[str, Dict[str, int]]:
    destination.mkdir(parents=True, exist_ok=True)

    fer = load_dataset("sxj1215/fer2013")["train"]
    fer_counts = export_rows(
        fer,
        label_getter=extract_fer2013_label,
        image_getter=lambda row: row["images"][0],
        prefix="fer2013",
        destination=destination,
        max_per_class=fer_max_per_class,
    )

    ckplus = load_dataset("AlirezaF138/ckplus-dataset")["train"]
    ck_counts = export_rows(
        ckplus,
        label_getter=extract_ckplus_label,
        image_getter=lambda row: row["image"],
        prefix="ckplus",
        destination=destination,
        max_per_class=None,
    )

    return {
        "fer2013_imported": fer_counts,
        "ckplus_imported": ck_counts,
    }


def main(destination: str, fer_max_per_class: Optional[int] = 1500) -> None:
    stats = import_public_datasets(Path(destination), fer_max_per_class=fer_max_per_class)
    print(stats)
