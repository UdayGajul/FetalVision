"""Shared dataset discovery, splitting, metrics, and model helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import Dataset
from torchvision import models, transforms

CLASSES = ("Trans-thalamic", "Trans-cerebellum", "Trans-ventricular")
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SEED = 2026


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def class_from_archive(source_archive: str) -> str | None:
    # Preparation records outer archives first, followed by `!` for nested
    # format archives. Use only the outer archive basename as the class source.
    outer_archive = source_archive.split("!", 1)[0]
    normalized = Path(outer_archive).stem.casefold().replace("_", "-").replace(" ", "-")
    for class_name in CLASSES:
        class_slug = class_name.casefold()
        if normalized == class_slug or normalized.startswith(class_slug + "-"):
            return class_name
    return None


def discover_images(processed_dir: Path) -> list[dict[str, str]]:
    index_path = processed_dir / "file_index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing preparation index: {index_path}")
    rows: list[dict[str, str]] = []
    with index_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") != "extracted" or row.get("category") != "images":
                continue
            source_archive = row.get("source_archive", "")
            # The prep script labels raster files from nested format exports
            # as images too. The Readme places original images at the outer
            # archive level, so exclude nested archive members from training.
            if "!" in source_archive:
                continue
            relative = row.get("output_path", "")
            path = processed_dir / relative
            label = class_from_archive(source_archive)
            if label is None or Path(relative).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if not path.is_file():
                continue
            rows.append({"image_path": Path(relative).as_posix(), "label": label,
                         "source_archive": source_archive})
    if not rows:
        raise ValueError("No classifiable images found in file_index.csv for the three requested planes.")
    return rows


def image_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def perceptual_hash(path: Path) -> int:
    """Compute a small difference hash to link resized/re-encoded image copies."""
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    comparisons = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in comparisons.reshape(-1):
        value = (value << 1) | int(bit)
    return value


def is_original_size_archive(source_archive: str) -> bool:
    outer = Path(source_archive.split("!", 1)[0]).stem.casefold()
    return "original-size" in outer or "orginal-size" in outer


def create_splits(processed_dir: Path, split_path: Path, seed: int = SEED) -> list[dict[str, str]]:
    """Build deterministic splits, grouping duplicate and size-variant copies."""
    rows = discover_images(processed_dir)
    # Build connected groups. Exact hashes catch identical copies anywhere;
    # perceptual hashes additionally connect likely resized/re-encoded copies
    # between archives marked original-size and their regular counterparts.
    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    exact_owner: dict[str, int] = {}
    visual_hashes: list[int] = []
    for index, row in enumerate(rows):
        path = processed_dir / row["image_path"]
        digest = image_digest(path)
        row["group_id"] = digest
        if digest in exact_owner:
            union(index, exact_owner[digest])
        else:
            exact_owner[digest] = index
        visual_hashes.append(perceptual_hash(path))

    by_class: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_class.setdefault(row["label"], []).append(index)
    for indices in by_class.values():
        for pos, left in enumerate(indices):
            left_is_original = is_original_size_archive(rows[left]["source_archive"])
            for right in indices[pos + 1:]:
                right_is_original = is_original_size_archive(rows[right]["source_archive"])
                if left_is_original == right_is_original:
                    continue
                if (visual_hashes[left] ^ visual_hashes[right]).bit_count() <= 8:
                    union(left, right)

    grouped_rows: dict[int, list[int]] = {}
    for index in range(len(rows)):
        grouped_rows.setdefault(find(index), []).append(index)
    groups: list[tuple[str, str]] = []
    valid_rows: list[dict[str, str]] = []
    excluded_conflicting_groups = 0
    excluded_conflicting_images = 0
    for members in grouped_rows.values():
        labels = {rows[index]["label"] for index in members}
        if len(labels) != 1:
            excluded_conflicting_groups += 1
            excluded_conflicting_images += len(members)
            continue
        group_id = min(rows[index]["group_id"] for index in members)
        for index in members:
            rows[index]["group_id"] = group_id
            valid_rows.append(rows[index])
        groups.append((group_id, next(iter(labels))))
    rows = valid_rows

    group_labels = [label for _, label in groups]
    group_ids = [digest for digest, _ in groups]
    train_val_ids, test_ids = train_test_split(
        group_ids, test_size=0.15, random_state=seed, stratify=group_labels
    )
    label_by_id = dict(groups)
    train_val_labels = [label_by_id[group] for group in train_val_ids]
    train_ids, val_ids = train_test_split(
        train_val_ids, test_size=0.1764705882, random_state=seed,
        stratify=train_val_labels
    )
    split_by_group = {group: "train" for group in train_ids}
    split_by_group.update({group: "validation" for group in val_ids})
    split_by_group.update({group: "test" for group in test_ids})
    for row in rows:
        row["split"] = split_by_group[row["group_id"]]

    split_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image_path", "label", "split", "group_id", "source_archive"]
    with split_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "seed": seed,
        "class_order": list(CLASSES),
        "split_grouping": "Exact SHA-256 matches plus perceptual difference-hash matches (Hamming distance <= 8) across original-size and regular archives within the same class",
        "counts": {split: sum(row["split"] == split for row in rows)
                   for split in ("train", "validation", "test")},
        "group_counts": {split: len({row["group_id"] for row in rows
                                     if row["split"] == split})
                         for split in ("train", "validation", "test")},
        "excluded_conflicting_groups": excluded_conflicting_groups,
        "excluded_conflicting_images": excluded_conflicting_images,
        "limitations": "Perceptual matching is heuristic: it can miss substantially transformed copies or group distinct, visually similar images.",
    }
    split_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                encoding="utf-8")
    return rows


def read_splits(split_path: Path, processed_dir: Path) -> list[dict[str, str]]:
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing split file: {split_path}. Create it with src/make_splits.py.")
    with split_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if not (processed_dir / row["image_path"]).is_file():
            raise FileNotFoundError(f"Indexed image is missing: {row['image_path']}")
    return rows


class PlaneImageDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], processed_dir: Path,
                 transform: transforms.Compose | None = None):
        self.rows = rows
        self.processed_dir = processed_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(self.processed_dir / row["image_path"]) as image:
            image = image.convert("RGB")
            if self.transform:
                image = self.transform(image)
        return image, CLASSES.index(row["label"])


def transforms_for(training: bool = False):
    steps = [transforms.Resize((224, 224))]
    if training:
        steps.extend([transforms.RandomHorizontalFlip(),
                      transforms.RandomRotation(8)])
    steps.extend([transforms.ToTensor(),
                  transforms.Normalize(mean=(0.485, 0.456, 0.406),
                                       std=(0.229, 0.224, 0.225))])
    return transforms.Compose(steps)


def make_model() -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def metrics_for(y_true: list[int], y_pred: list[int]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), average="macro", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(CLASSES)))
        ).tolist(),
        "class_order": list(CLASSES),
    }
