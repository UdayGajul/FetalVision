#!/usr/bin/env python3
"""Discover and stage validated YOLO labels using data/processed/file_index.csv.

The source archives are never changed. This script discovers format archives,
class metadata, annotation files, and image links from the preparation index.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from pathlib import Path, PurePosixPath

import numpy as np
import yaml
from PIL import Image

CLASSES = ("Brain", "CSP", "Lateral ventricles")
ALIASES = {
    "brain": 0, "csp": 1,
    "lv": 2, "lateral ventricle": 2, "lateral ventricles": 2,
}
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def read_index(processed: Path) -> list[dict[str, str]]:
    index = processed / "file_index.csv"
    if not index.is_file():
        raise FileNotFoundError(f"Missing preparation index: {index}")
    with index.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def is_yolo_source(row: dict[str, str]) -> bool:
    return any("yolo" in part.casefold()
               for part in row.get("source_archive", "").split("!"))


def load_class_names(rows: list[dict[str, str]], processed: Path) -> tuple[dict[int, int], str]:
    candidates = []
    for row in rows:
        if row.get("status") != "extracted" or not is_yolo_source(row):
            continue
        member = row.get("source_member", "")
        if PurePosixPath(member).suffix.casefold() not in {".yaml", ".yml", ".names"}:
            continue
        path = processed / row.get("output_path", "")
        if path.is_file():
            candidates.append((row, path))
    for row, path in candidates:
        suffix = PurePosixPath(row.get("source_member", "")).suffix.casefold()
        if suffix == ".names":
            try:
                lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            except (OSError, UnicodeError):
                continue
            indexed = {index: name for index, name in enumerate(lines)}
        else:
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, yaml.YAMLError):
                continue
            names = data.get("names") if isinstance(data, dict) else None
            if isinstance(names, list):
                indexed = {index: name for index, name in enumerate(names)}
            elif isinstance(names, dict):
                try:
                    indexed = {int(index): name for index, name in names.items()}
                except (TypeError, ValueError):
                    continue
            else:
                continue
        id_map: dict[int, int] = {}
        for source_id, name in indexed.items():
            target_id = ALIASES.get(str(name).strip().casefold())
            if target_id is not None:
                id_map[source_id] = target_id
        if id_map and set(id_map.values()) == set(range(len(CLASSES))):
            return id_map, f"{row['source_archive']}!{row['source_member']}"
    raise ValueError(
        "Could not find YOLO class metadata mapping all three targets (Brain, CSP, LV/Lateral ventricles) "
        "in a YAML or .names file indexed from a YOLO archive. Inspect the YOLO export and its class metadata; "
        "numeric class IDs will not be guessed."
    )


def normalized_member_key(member: str) -> str:
    path = PurePosixPath(member)
    parts = [part.casefold() for part in path.parts
             if part.casefold() not in {"images", "labels"}]
    if parts:
        parts[-1] = PurePosixPath(parts[-1]).stem
    return "/".join(parts)


def parse_yolo_label(path: Path, id_map: dict[int, int]) -> tuple[list[str] | None, str]:
    """Validate standard normalized YOLO detection rows without guessing IDs."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        return None, f"unreadable annotation: {exc}"
    output = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        columns = line.split()
        if len(columns) != 5:
            return None, f"line {line_number} has {len(columns)} columns; expected 5-value detection rows"
        try:
            class_value = float(columns[0])
            coordinates = [float(value) for value in columns[1:]]
        except ValueError:
            return None, f"line {line_number} contains non-numeric values"
        if not np.isfinite(class_value) or any(not np.isfinite(value) for value in coordinates):
            return None, f"line {line_number} contains a non-finite value"
        source_id = int(class_value)
        if class_value != source_id or source_id not in id_map:
            return None, f"line {line_number} has unmapped class ID {columns[0]}"
        if any(value < 0.0 or value > 1.0 for value in coordinates):
            return None, f"line {line_number} coordinates are not normalized to [0, 1]"
        if coordinates[2] <= 0.0 or coordinates[3] <= 0.0:
            return None, f"line {line_number} has a non-positive box width or height"
        output.append(" ".join([str(id_map[source_id]), *[f"{value:.8g}" for value in coordinates]]))
    # A present empty file is a valid explicit negative image.
    return output, ""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def difference_hash(path: Path) -> int:
    """Small dHash for linking resized/re-encoded original-size variants."""
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    value = 0
    for bit in (pixels[:, 1:] > pixels[:, :-1]).reshape(-1):
        value = (value << 1) | int(bit)
    return value


def outer_class(source_archive: str) -> str | None:
    name = Path(source_archive.split("!", 1)[0]).stem.casefold().replace("_", "-").replace(" ", "-")
    return next((label for label in ("trans-thalamic", "trans-cerebellum", "trans-ventricular")
                 if name == label or name.startswith(label + "-")), None)


def is_original_size(source_archive: str) -> bool:
    name = Path(source_archive.split("!", 1)[0]).stem.casefold()
    return "original-size" in name or "orginal-size" in name


def build_dataset(processed: Path, output: Path, seed: int = 2026,
                  overwrite: bool = False) -> dict:
    processed_resolved, output_resolved = processed.resolve(), output.resolve()
    data_dir = processed_resolved.parent
    if output_resolved == processed_resolved or processed_resolved in output_resolved.parents:
        raise ValueError("YOLO staging output must be outside the shared preparation directory.")
    if output_resolved.parent != data_dir or output_resolved.name == "raw":
        raise ValueError("YOLO staging output must be a sibling of processed under data/ and cannot be raw.")
    rows = read_index(processed)
    id_map, metadata_source = load_class_names(rows, processed)
    images = [row for row in rows if row.get("status") == "extracted"
              and row.get("category") == "images"
              and (is_yolo_source(row) or "!" not in row.get("source_archive", ""))
              and PurePosixPath(row.get("output_path", "")).suffix.casefold() in IMAGE_EXTENSIONS
              and (processed / row.get("output_path", "")).is_file()]
    annotations = [row for row in rows if row.get("status") == "extracted"
                   and row.get("category") == "labels" and is_yolo_source(row)
                   and PurePosixPath(row.get("source_member", "")).suffix.casefold() == ".txt"
                   and PurePosixPath(row.get("source_member", "")).name.casefold() != "train.txt"
                   and (processed / row.get("output_path", "")).is_file()]

    by_archive_key: dict[tuple[str, str], list[dict[str, str]]] = {}
    by_outer_stem: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in images:
        key = (row.get("source_archive", ""), normalized_member_key(row.get("source_member", "")))
        by_archive_key.setdefault(key, []).append(row)
        outer_key = (row.get("source_archive", "").split("!", 1)[0],
                     PurePosixPath(row.get("source_member", "")).stem.casefold())
        by_outer_stem.setdefault(outer_key, []).append(row)

    discovered = []
    audit = []
    for annotation in annotations:
        archive = annotation.get("source_archive", "")
        member = annotation.get("source_member", "")
        key = (archive, normalized_member_key(member))
        matches = by_archive_key.get(key, [])
        if not matches:
            # Fallback to a unique same-stem image within this exact nested archive or its outer archive.
            stem = PurePosixPath(member).stem.casefold()
            matches = [row for row in images
                       if row.get("source_archive", "") == archive
                       and PurePosixPath(row.get("source_member", "")).stem.casefold() == stem]
        if not matches:
            outer_archive = archive.split("!", 1)[0]
            stem = PurePosixPath(member).stem.casefold()
            matches = by_outer_stem.get((outer_archive, stem), [])
        if len(matches) != 1:
            audit.append({"source_archive": archive, "annotation": member,
                          "status": "unmapped" if not matches else "ambiguous",
                          "candidate_count": len(matches)})
            continue
        annotation_path = processed / annotation["output_path"]
        parsed, issue = parse_yolo_label(annotation_path, id_map)
        if parsed is None:
            audit.append({"source_archive": archive, "annotation": member,
                          "status": "unsupported_format", "detail": issue})
            continue
        image = matches[0]
        image_path = processed / image["output_path"]
        discovered.append({"image": image, "annotation": annotation,
                           "labels": parsed, "image_hash": sha256(image_path),
                           "visual_hash": difference_hash(image_path)})
        audit.append({"source_archive": archive, "annotation": member,
                      "image": image.get("source_member", ""),
                      "status": "mapped", "box_count": len(parsed)})

    if not discovered:
        output.mkdir(parents=True, exist_ok=True)
        (output / "annotation_report.json").write_text(json.dumps({
            "class_metadata_source": metadata_source,
            "classes": list(CLASSES),
            "annotation_format": "expected normalized YOLO detection rows",
            "valid_pairs": 0,
            "audit": audit,
        }, indent=2) + "\n", encoding="utf-8")
        raise ValueError(f"No valid YOLO annotation/image pairs were found. Review {output / 'annotation_report.json'}.")

    # Join exact duplicate files and likely resized/re-encoded copies between
    # regular and original-size archives before assigning splits.
    parents = list(range(len(discovered)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parents[root_right] = root_left

    exact_owner: dict[str, int] = {}
    for index, item in enumerate(discovered):
        prior = exact_owner.setdefault(item["image_hash"], index)
        union(index, prior)
    for left in range(len(discovered)):
        left_row = discovered[left]["image"]
        left_original = is_original_size(left_row.get("source_archive", ""))
        left_class = outer_class(left_row.get("source_archive", ""))
        for right in range(left + 1, len(discovered)):
            right_row = discovered[right]["image"]
            if left_original == is_original_size(right_row.get("source_archive", "")):
                continue
            if left_class is None or left_class != outer_class(right_row.get("source_archive", "")):
                continue
            if (discovered[left]["visual_hash"] ^ discovered[right]["visual_hash"]).bit_count() <= 8:
                union(left, right)

    group_for_item = [discovered[index]["image_hash"] for index in range(len(discovered))]
    members_by_root: dict[int, list[int]] = {}
    for index in range(len(discovered)):
        members_by_root.setdefault(find(index), []).append(index)
    for members in members_by_root.values():
        group_id = min(discovered[index]["image_hash"] for index in members)
        for index in members:
            group_for_item[index] = group_id
    group_ids = sorted(set(group_for_item))
    rng = random.Random(seed)
    rng.shuffle(group_ids)
    n = len(group_ids)
    n_test = max(1, round(n * 0.10)) if n >= 3 else 0
    n_val = max(1, round(n * 0.10)) if n - n_test >= 3 else 0
    assignments = {group: "train" for group in group_ids}
    for group in group_ids[:n_test]:
        assignments[group] = "test"
    for group in group_ids[n_test:n_test + n_val]:
        assignments[group] = "val"

    # Replace only the generated YOLO staging directory, never raw archives or
    # the shared preparation output. Refuse accidental overlap with source data.
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {output}. Choose another path or pass --overwrite.")
        shutil.rmtree(output)
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    for index, item in enumerate(discovered):
        split = assignments[group_for_item[index]]
        ext = PurePosixPath(item["image"]["output_path"]).suffix.lower()
        sample_name = f"sample_{index:06d}{ext}"
        shutil.copy2(processed / item["image"]["output_path"], output / "images" / split / sample_name)
        (output / "labels" / split / f"sample_{index:06d}.txt").write_text(
            "\n".join(item["labels"]) + ("\n" if item["labels"] else ""), encoding="utf-8")

    yaml_data = {
        "path": str(output.resolve()),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {index: name for index, name in enumerate(CLASSES)},
    }
    (output / "dataset.yaml").write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")
    report = {
        "source_index": str((processed / "file_index.csv").resolve()),
        "class_metadata_source": metadata_source,
        "classes": list(CLASSES),
        "class_id_mapping": {str(source): CLASSES[target] for source, target in sorted(id_map.items())},
        "annotation_format": "validated normalized YOLO detection rows: class_id x_center y_center width height",
        "mapping_rule": "same nested YOLO archive plus normalized source-member path/stem; ambiguous or unmatched annotations excluded",
        "split_grouping": "Exact SHA-256 matches plus dHash matches (Hamming distance <= 8) across regular and original-size archives within the same plane class; perceptual matching is heuristic.",
        "counts": {split: sum(assignments[group_for_item[index]] == split
                               for index, item in enumerate(discovered))
                   for split in ("train", "val", "test")},
        "missing_annotation_images": "Images without a mapped annotation are excluded; present empty annotation files are retained as explicit negatives.",
        "audit": audit,
    }
    (output / "annotation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=root / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=root / "data" / "processed_yolo")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the generated output directory (never the raw dataset).")
    args = parser.parse_args()
    report = build_dataset(args.processed_dir, args.output_dir, args.seed, args.overwrite)
    print(json.dumps({key: value for key, value in report.items() if key != "audit"}, indent=2))


if __name__ == "__main__":
    main()
