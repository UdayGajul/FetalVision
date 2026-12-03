#!/usr/bin/env python3
"""Convert inspected indexed masks into a staged four-class U-Net dataset.

Run inspect_segmentation_masks.py first. No color or class-ID assumptions are
made: every observed mask value must be explicitly mapped in the JSON config.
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
from PIL import Image

CLASSES = ("Background", "Brain", "CSP", "Lateral ventricles")
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def is_segmentation_archive(source: str) -> bool:
    return any("segment" in Path(part).stem.casefold() or "mask" in Path(part).stem.casefold()
               for part in source.split("!")[1:])


def safe_path(root: Path, relative: str) -> Path:
    base = root.resolve()
    path = (root / relative).resolve()
    if base not in path.parents:
        raise ValueError(f"Indexed path escapes processed directory: {relative}")
    return path


def pixel_key(value) -> str:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list):
        return ",".join(str(int(part)) for part in value)
    return str(int(value))


def read_index(processed: Path) -> list[dict[str, str]]:
    with (processed / "file_index.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_split_assignments(processed: Path) -> tuple[dict[str, str], dict[str, str], list[tuple[int, str, str]]]:
    path = processed / "splits.csv"
    by_path: dict[str, str] = {}
    by_hash: dict[str, str] = {}
    by_visual: list[tuple[int, str, str]] = []
    if not path.is_file():
        return by_path, by_hash, by_visual
    with path.open(newline="", encoding="utf-8") as handle:
        split_rows = list(csv.DictReader(handle))
    total = len(split_rows)
    print(f"Indexing {total} existing split rows for image matching...", flush=True)
    progress_interval = max(1, min(500, total // 20 or 1))
    for position, row in enumerate(split_rows, start=1):
        split = row.get("split", "")
        if split not in {"train", "validation", "val", "test"}:
            continue
        canonical = "val" if split == "validation" else split
        by_path[row.get("image_path", "")] = canonical
        if row.get("group_id"):
            prior = by_hash.get(row["group_id"])
            if prior and prior != canonical:
                raise ValueError("Existing plane split file has a duplicate-image group in multiple splits.")
            by_hash[row["group_id"]] = canonical
        image_path = row.get("image_path", "")
        source_image = processed / image_path
        label = row.get("label", "")
        if image_path and source_image.is_file() and label in {
                "Trans-thalamic", "Trans-cerebellum", "Trans-ventricular"}:
            by_visual.append((difference_hash(source_image), canonical, label))
        if position % progress_interval == 0 or position == total:
            print(f"Indexed {position}/{total} existing split rows", flush=True)
    return by_path, by_hash, by_visual


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def difference_hash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    value = 0
    for bit in (pixels[:, 1:] > pixels[:, :-1]).reshape(-1):
        value = (value << 1) | int(bit)
    return value


def archive_class(source_archive: str) -> str | None:
    name = Path(source_archive.split("!", 1)[0]).stem.casefold().replace("_", "-").replace(" ", "-")
    return next((label for label in ("trans-thalamic", "trans-cerebellum", "trans-ventricular")
                 if name == label or name.startswith(label + "-")), None)


def is_original_size(source_archive: str) -> bool:
    name = Path(source_archive.split("!", 1)[0]).stem.casefold()
    return "original-size" in name or "orginal-size" in name


def main_prepare(processed: Path, output: Path, mapping_path: Path,
                 report_path: Path, overwrite: bool, seed: int) -> dict:
    if not (processed / "file_index.csv").is_file():
        raise FileNotFoundError(f"Missing preparation index in {processed}")
    if output.resolve() == processed.resolve() or processed.resolve() in output.resolve().parents:
        raise ValueError("Segmentation staging output must not replace or be inside data/processed.")
    data_dir = processed.resolve().parent
    if output.resolve().parent != data_dir or output.resolve().name == "raw":
        raise ValueError("Segmentation output must be a sibling of processed under data/ and cannot be raw.")
    inspection_path = report_path
    if not inspection_path.is_file():
        raise FileNotFoundError(f"Run src/inspect_segmentation_masks.py first: missing {inspection_path}")
    inspection = json.loads(inspection_path.read_text(encoding="utf-8"))
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if list(mapping.get("class_order", [])) != list(CLASSES):
        raise ValueError(f"Mapping config class_order must be {list(CLASSES)}")
    observed_map = mapping.get("value_to_class", {})
    if not observed_map:
        raise ValueError("Set value_to_class from observed values in the segmentation inspection report.")
    class_to_id = {name: index for index, name in enumerate(CLASSES)}
    value_to_id = {}
    for value, class_name in observed_map.items():
        if class_name not in class_to_id:
            raise ValueError(f"Unknown class name in value_to_class: {class_name}")
        value_to_id[str(value)] = class_to_id[class_name]
    inspected_by_mask = {entry["mask_output_path"]: entry for entry in inspection.get("masks", [])}
    included_masks = set(mapping.get("include_mask_output_paths", []))
    if not included_masks:
        raise ValueError("Select actual segmentation mask paths in include_mask_output_paths after reviewing the inspection report.")
    unknown_includes = included_masks - set(inspected_by_mask)
    if unknown_includes:
        raise ValueError(f"Included mask paths are not in the inspection report: {sorted(unknown_includes)}")
    print(f"Preparing {len(included_masks)} selected masks and image pairs...", flush=True)
    rows = read_index(processed)
    rows_by_path = {row.get("output_path", ""): row for row in rows}
    overrides = {entry.get("mask_output_path"): entry
                 for entry in mapping.get("pair_overrides", [])
                 if entry.get("mask_output_path")}
    split_by_path, split_by_group, split_by_visual = load_split_assignments(processed)

    paired = []
    audit = []
    total_masks = len(included_masks)
    pair_progress_interval = max(1, min(100, total_masks // 20 or 1))
    for position, mask_path_rel in enumerate(sorted(included_masks), start=1):
        if position % pair_progress_interval == 0 or position == total_masks:
            print(f"Processing mask {position}/{total_masks}", flush=True)
        inspected = inspected_by_mask[mask_path_rel]
        mask_row = rows_by_path.get(mask_path_rel)
        if not mask_row or mask_row.get("status") != "extracted":
            audit.append({"mask": mask_path_rel, "status": "missing_index_record"})
            continue
        override = overrides.get(mask_path_rel, {})
        image_rel = override.get("image_output_path") or inspected.get("suggested_image_output_path")
        if not image_rel:
            audit.append({"mask": mask_path_rel, "status": "unmatched_or_ambiguous"})
            continue
        image_row = rows_by_path.get(image_rel)
        if not image_row or image_row.get("status") != "extracted" or image_row.get("category") != "images":
            audit.append({"mask": mask_path_rel, "image": image_rel, "status": "invalid_image_index_record"})
            continue
        if Path(image_rel).suffix.lower() not in IMAGE_SUFFIXES:
            audit.append({"mask": mask_path_rel, "image": image_rel, "status": "unsupported_image_extension"})
            continue
        if mask_row.get("source_archive", "").split("!", 1)[0] != image_row.get("source_archive", "").split("!", 1)[0]:
            audit.append({"mask": mask_path_rel, "image": image_rel, "status": "outer_archive_mismatch"})
            continue

        image_path = safe_path(processed, image_rel)
        mask_path = safe_path(processed, mask_path_rel)
        if not image_path.is_file() or not mask_path.is_file():
            audit.append({"mask": mask_path_rel, "image": image_rel, "status": "missing_file"})
            continue
        try:
            with Image.open(mask_path) as source_mask:
                pixel_data = np.asarray(source_mask)
            if pixel_data.ndim == 3 and pixel_data.shape[2] == 4:
                values = np.unique(pixel_data.reshape(-1, 4), axis=0)
            elif pixel_data.ndim == 3:
                values = np.unique(pixel_data.reshape(-1, pixel_data.shape[2]), axis=0)
            else:
                values = np.unique(pixel_data)
            actual_values = {pixel_key(value) for value in values}
            selected_map = value_to_id
            if override.get("value_to_class"):
                selected_map = {}
                for value, class_name in override["value_to_class"].items():
                    if class_name not in class_to_id:
                        raise ValueError(f"Unknown per-mask class name: {class_name}")
                    selected_map[str(value)] = class_to_id[class_name]
            unknown = actual_values - set(selected_map)
            if unknown:
                audit.append({"mask": mask_path_rel, "image": image_rel,
                              "status": "unmapped_pixel_values", "values": sorted(unknown)[:100]})
                continue
        except (OSError, ValueError) as exc:
            audit.append({"mask": mask_path_rel, "image": image_rel,
                          "status": "unreadable_mask", "detail": str(exc)})
            continue

        digest = file_hash(image_path)
        split = split_by_path.get(image_rel)
        if split is None and digest in split_by_group:
            split = split_by_group[digest]
        # A dHash match is useful only within the same labeled plane class.
        # Diverse fetal-head images have no classifier split label, so matching
        # them against all plane classes can produce false multi-split conflicts.
        image_class = archive_class(image_row.get("source_archive", ""))
        if split is None and split_by_visual and image_class is not None:
            image_visual_hash = difference_hash(image_path)
            visual_splits = {existing_split
                             for existing_hash, existing_split, existing_class in split_by_visual
                             if existing_class == image_class
                             if (image_visual_hash ^ existing_hash).bit_count() <= 8}
            if len(visual_splits) > 1:
                raise ValueError(f"Image visually matches existing samples in multiple splits: {image_rel}")
            if visual_splits:
                split = next(iter(visual_splits))
        paired.append({"image": image_rel, "mask": mask_path_rel, "digest": digest,
                       "source_archive": image_row.get("source_archive", ""),
                       "value_to_id": selected_map,
                       "split": split, "pixel_shape": list(pixel_data.shape)})
        audit.append({"mask": mask_path_rel, "image": image_rel,
                      "status": "mapped", "split_source": "existing_plane_split" if split else "fallback_needed"})

    if not paired:
        raise ValueError("No image/mask pairs passed mapping and pixel-value validation. See inspection report and mapping config.")
    # Existing plane split assignments are reused by image path or matching
    # group hash. Remaining image hashes get one deterministic assignment.
    existing_split_by_digest: dict[str, str] = {}
    for item in paired:
        if item["split"] is not None:
            prior = existing_split_by_digest.setdefault(item["digest"], item["split"])
            if prior != item["split"]:
                raise ValueError("Identical source images have conflicting existing split assignments.")
    for item in paired:
        if item["split"] is None and item["digest"] in existing_split_by_digest:
            item["split"] = existing_split_by_digest[item["digest"]]
    missing_items = [item for item in paired if item["split"] is None]
    missing_digests = sorted({item["digest"] for item in missing_items})
    print(f"Assigning splits for {len(missing_digests)} images without a reused plane split...",
          flush=True)
    digest_parent = {digest: digest for digest in missing_digests}

    def find_digest(digest: str) -> str:
        while digest_parent[digest] != digest:
            digest_parent[digest] = digest_parent[digest_parent[digest]]
            digest = digest_parent[digest]
        return digest

    visual_rows = []
    seen_images = set()
    for item in missing_items:
        if item["image"] in seen_images:
            continue
        seen_images.add(item["image"])
        visual_rows.append((item, difference_hash(safe_path(processed, item["image"]))))
    for left in range(len(visual_rows)):
        left_item, left_hash = visual_rows[left]
        left_archive = left_item["source_archive"]
        left_class = archive_class(left_archive)
        for right in range(left + 1, len(visual_rows)):
            right_item, right_hash = visual_rows[right]
            right_archive = right_item["source_archive"]
            if is_original_size(left_archive) == is_original_size(right_archive):
                continue
            if left_class is None or left_class != archive_class(right_archive):
                continue
            if (left_hash ^ right_hash).bit_count() <= 8:
                root_left, root_right = find_digest(left_item["digest"]), find_digest(right_item["digest"])
                if root_left != root_right:
                    digest_parent[root_right] = root_left
    missing_groups_by_root: dict[str, list[str]] = {}
    for digest in missing_digests:
        missing_groups_by_root.setdefault(find_digest(digest), []).append(digest)
    missing_groups = sorted(missing_groups_by_root)
    random.Random(seed).shuffle(missing_groups)
    n = len(missing_groups)
    n_test = max(1, round(n * 0.10)) if n >= 3 else 0
    n_val = max(1, round(n * 0.10)) if n - n_test >= 3 else 0
    fallback = {root_digest: "train" for root_digest in missing_groups}
    for digest in missing_groups[:n_test]:
        fallback[digest] = "test"
    for digest in missing_groups[n_test:n_test + n_val]:
        fallback[digest] = "val"
    for item in paired:
        if item["split"] is None:
            item["split"] = fallback[find_digest(item["digest"])]

    if output.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {output}; pass --overwrite to replace generated segmentation files.")
    if output.exists():
        shutil.rmtree(output)
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "masks" / split).mkdir(parents=True, exist_ok=True)

    by_image: dict[str, list[dict]] = {}
    for item in paired:
        by_image.setdefault(item["image"], []).append(item)
    manifest_rows = []
    staged_total = len(by_image)
    stage_progress_interval = max(1, min(100, staged_total // 20 or 1))
    for number, (image_rel, image_items) in enumerate(sorted(by_image.items())):
        item = image_items[0]
        split = item["split"]
        stem = f"sample_{number:06d}"
        source_image = safe_path(processed, image_rel)
        shutil.copy2(source_image, output / "images" / split / f"{stem}{source_image.suffix.lower()}")
        combined = None
        for mask_item in image_items:
            source_mask = safe_path(processed, mask_item["mask"])
            with Image.open(source_mask) as source:
                array = np.asarray(source)
            mask_map = mask_item["value_to_id"]
            if array.ndim == 3:
                flat = array.reshape(-1, array.shape[2])
                encoded = np.fromiter((mask_map[pixel_key(value)] for value in flat),
                                      dtype=np.uint8, count=len(flat)).reshape(array.shape[:2])
            else:
                encoded = np.fromiter((mask_map[pixel_key(value)] for value in array.reshape(-1)),
                                      dtype=np.uint8, count=array.size).reshape(array.shape)
            if combined is None:
                combined = np.zeros(encoded.shape, dtype=np.uint8)
            if combined.shape != encoded.shape:
                raise ValueError(f"Masks paired to {image_rel} have different dimensions; review their mapping.")
            occupied = (combined > 0) & (encoded > 0) & (combined != encoded)
            if np.any(occupied):
                raise ValueError(f"Overlapping per-class masks conflict for image {image_rel}.")
            combined[encoded > 0] = encoded[encoded > 0]
        staged_mask = output / "masks" / split / f"{stem}.png"
        Image.fromarray(combined, mode="L").save(staged_mask)
        manifest_rows.append({
            "source_image_path": image_rel,
            "source_image_member": rows_by_path[image_rel].get("source_member", ""),
            "source_archive": rows_by_path[image_rel].get("source_archive", ""),
            "source_mask_paths": json.dumps([mask_item["mask"] for mask_item in image_items]),
            "staged_image_path": (Path("images") / split / f"{stem}{source_image.suffix.lower()}").as_posix(),
            "staged_mask_path": (Path("masks") / split / f"{stem}.png").as_posix(),
            "split": split,
            "image_sha256": item["digest"],
        })
        if (number + 1) % stage_progress_interval == 0 or number + 1 == staged_total:
            print(f"Staged {number + 1}/{staged_total} image/mask pairs", flush=True)

    report = {
        "classes": list(CLASSES),
        "class_ids": {name: index for index, name in enumerate(CLASSES)},
        "mask_value_mapping": observed_map,
        "image_mask_pairs": len(paired),
        "staged_images": len(by_image),
        "reused_existing_plane_splits": sum(items[0]["digest"] in existing_split_by_digest
                                             for items in by_image.values()),
        "fallback_split_groups": len(missing_groups),
        "split_counts": {split: sum(items[0]["split"] == split for items in by_image.values())
                         for split in ("train", "val", "test")},
        "annotation_interpretation": "Masks are approximate geometric annotations; metrics measure agreement with supplied masks, not exact anatomical boundaries.",
        "audit": audit,
    }
    (output / "dataset_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "dataset.json").write_text(json.dumps({"root": str(output.resolve()),
        "class_order": list(CLASSES), "splits": ["train", "val", "test"]}, indent=2) + "\n",
        encoding="utf-8")
    with (output / "pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=root / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=root / "data" / "processed_segmentation")
    parser.add_argument("--inspection-report", type=Path, default=root / "data" / "processed" / "segmentation_inspection.json")
    parser.add_argument("--mapping", type=Path, default=root / "configs" / "segmentation_mask_mapping.json")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    report = main_prepare(args.processed_dir, args.output_dir, args.mapping,
                          args.inspection_report, args.overwrite, args.seed)
    print(json.dumps({key: value for key, value in report.items() if key != "audit"}, indent=2))


if __name__ == "__main__":
    main()
