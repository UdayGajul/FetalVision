#!/usr/bin/env python3
"""Inspect indexed segmentation mask candidates and propose image matches.

This reads files already present under data/processed. It does not extract or
modify source archives. Pixel values are reported verbatim; no class IDs are
inferred.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def outer_archive(source: str) -> str:
    return source.split("!", 1)[0]


def is_segmentation_archive(source: str) -> bool:
    parts = source.split("!")[1:]
    return any("segment" in Path(part).stem.casefold() or
               "mask" in Path(part).stem.casefold() for part in parts)


def member_key(member: str) -> str:
    parts = [part.casefold() for part in PurePosixPath(member).parts
             if part.casefold() not in {"images", "masks", "mask", "labels",
                                         "annotations", "segmentation"}]
    if parts:
        stem = PurePosixPath(parts[-1]).stem
        for suffix in ("_mask", "-mask", "_segmentation", "-segmentation", "_label", "-label"):
            if stem.endswith(suffix):
                stem = stem[:-len(suffix)]
        parts[-1] = stem
    return "/".join(parts)


def encode_pixel(value) -> str:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list):
        return ",".join(str(int(part)) for part in value)
    return str(int(value))


def inspect_mask(path: Path) -> dict:
    with Image.open(path) as image:
        mode = image.mode
        size = list(image.size)
        pixels = np.asarray(image)
    if pixels.ndim == 3 and pixels.shape[2] == 4:
        # Preserve alpha as part of the identity when it varies; discarding it
        # could merge distinct palette values and corrupt class conversion.
        flattened = pixels.reshape(-1, 4)
    elif pixels.ndim == 3:
        flattened = pixels.reshape(-1, pixels.shape[2])
    else:
        flattened = pixels.reshape(-1)
    unique, counts = np.unique(flattened, axis=0, return_counts=True)
    order = np.argsort(counts)[::-1]
    values = [{"value": encode_pixel(unique[index]), "pixels": int(counts[index])}
              for index in order[:256]]
    return {"mode": mode, "width": size[0], "height": size[1],
            "unique_value_count": int(len(unique)), "most_common_values": values,
            "values_truncated": len(unique) > 256}


def build_image_lookup(rows: list[dict[str, str]], processed: Path):
    """Index potential images once instead of rescanning the file index per mask."""
    lookup: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        if row.get("status") != "extracted" or row.get("category") != "images":
            continue
        if PurePosixPath(row.get("output_path", "")).suffix.casefold() not in IMAGE_SUFFIXES:
            continue
        candidate = processed / row.get("output_path", "")
        if not candidate.is_file():
            continue
        key = (outer_archive(row.get("source_archive", "")),
               member_key(row.get("source_member", "")))
        lookup.setdefault(key, []).append(row)
    return lookup


def propose_image(mask_row: dict[str, str], image_lookup):
    key = (outer_archive(mask_row.get("source_archive", "")),
           member_key(mask_row.get("source_member", "")))
    candidates = [row for row in image_lookup.get(key, [])
                  if row.get("output_path") != mask_row.get("output_path")]
    # A match is only proposed when the indexed member-path key is unique.
    if len(candidates) == 1:
        return candidates[0], "unique_member_path_key"
    return None, "unmatched" if not candidates else "ambiguous"


def inspect(processed: Path, report_path: Path) -> dict:
    index_path = processed / "file_index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing preparation index: {index_path}")
    with index_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    masks = [row for row in rows if row.get("status") == "extracted"
             and row.get("category") == "images"
             and is_segmentation_archive(row.get("source_archive", ""))
             and PurePosixPath(row.get("output_path", "")).suffix.casefold() in IMAGE_SUFFIXES]
    image_lookup = build_image_lookup(rows, processed)
    total = len(masks)
    print(f"Found {total} candidate mask image(s); inspecting pixels and image matches...",
          flush=True)
    records = []
    progress_interval = max(1, min(100, total // 20 or 1))
    for position, row in enumerate(masks, start=1):
        path = processed / row.get("output_path", "")
        record = {"mask_output_path": row.get("output_path", ""),
                  "source_archive": row.get("source_archive", ""),
                  "source_member": row.get("source_member", "")}
        try:
            record.update(inspect_mask(path))
        except (OSError, ValueError) as exc:
            record.update({"inspection_error": str(exc)})
        image, mapping_status = propose_image(row, image_lookup)
        record["image_mapping_status"] = mapping_status
        record["suggested_image_output_path"] = image.get("output_path") if image else None
        record["suggested_image_source_member"] = image.get("source_member") if image else None
        records.append(record)
        if position % progress_interval == 0 or position == total:
            print(f"Inspected {position}/{total} candidate masks", flush=True)
    report = {
        "index": str(index_path.resolve()),
        "candidate_count": len(records),
        "mask_detection_rule": "raster candidates from archives whose nested source archive name contains 'segment' or 'mask'; inspect the entries and select actual masks in the mapping config",
        "image_mapping_rule": "unique normalized source-member key in the same outer archive; all suggestions require review",
        "class_ids_inferred": False,
        "masks": records,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=root / "data" / "processed")
    parser.add_argument("--report", type=Path, default=root / "data" / "processed" / "segmentation_inspection.json")
    args = parser.parse_args()
    result = inspect(args.processed_dir, args.report)
    print(f"Inspected {result['candidate_count']} candidate masks; report: {args.report}")


if __name__ == "__main__":
    main()
