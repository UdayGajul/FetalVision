#!/usr/bin/env python3
"""Measure segmented fetal structures using explicitly verified pixel scales.

This reports generic axis-aligned extents and pixel area. These are not
clinical measurement definitions and are not claimed to be BPD or head
circumference.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

CLASSES = {"Brain": 1, "CSP": 2, "Lateral ventricles": 3}
SCALE_MODES = {"mm_per_pixel", "pixels_per_mm"}


def normalized(value: str) -> str:
    return str(value).strip().replace("\\", "/").casefold()


def image_key(member: str, mode: str) -> str:
    normalized_member = normalized(member)
    name = PurePosixPath(normalized_member).name
    if mode == "member_path":
        return normalized_member
    if mode == "basename":
        return name
    if mode == "stem":
        return PurePosixPath(name).stem
    raise ValueError(f"Unsupported image_key_mode: {mode}")


def column_index(column, header: list[str] | None, row_length: int) -> int:
    if isinstance(column, int):
        index = column
    elif header is not None:
        matches = [i for i, value in enumerate(header) if value.strip() == str(column).strip()]
        if len(matches) != 1:
            raise ValueError(f"CSV column name is missing or ambiguous: {column!r}")
        index = matches[0]
    else:
        raise ValueError(f"Column {column!r} must be a zero-based integer when CSV has no header")
    if index < 0 or index >= row_length:
        raise ValueError(f"CSV column index out of range: {index}")
    return index


def read_scale_rows(processed: Path, index_rows: list[dict], rules: list[dict]) -> dict[str, list[dict]]:
    csv_index = {row.get("output_path", ""): row for row in index_rows
                 if row.get("category") == "pixel_to_mm" and row.get("status") == "extracted"}
    by_outer: dict[str, list[dict]] = {}
    for rule in rules:
        if rule.get("scale_interpretation") not in SCALE_MODES:
            raise ValueError("Every CSV rule must explicitly set scale_interpretation to mm_per_pixel or pixels_per_mm.")
        delimiter = rule.get("delimiter")
        if not isinstance(delimiter, str) or len(delimiter) != 1:
            raise ValueError("Every CSV rule must set the verified one-character delimiter.")
        if not isinstance(rule.get("has_header"), bool):
            raise ValueError("Every CSV rule must explicitly set has_header to true or false after inspection.")
        if rule.get("image_key_mode") not in {"member_path", "basename", "stem"}:
            raise ValueError("image_key_mode must be verified as member_path, basename, or stem.")
        csv_path_rel = rule.get("csv_output_path", "")
        if csv_path_rel not in csv_index:
            raise ValueError(f"CSV path is not indexed as pixel_to_mm: {csv_path_rel}")
        path = processed / csv_path_rel
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle, delimiter=delimiter))
        if not rows:
            continue
        header = rows[0] if rule.get("has_header") else None
        data_rows = rows[1:] if header is not None else rows
        first_data = next((row for row in data_rows if row), None)
        if first_data is None:
            continue
        key_col = column_index(rule.get("image_key_column"), header, len(first_data))
        x_col = column_index(rule.get("horizontal_scale_column"), header, len(first_data))
        y_col = column_index(rule.get("vertical_scale_column"), header, len(first_data))
        entries = []
        for row_number, row in enumerate(data_rows, start=2 if header is not None else 1):
            if max(key_col, x_col, y_col) >= len(row):
                continue
            key = normalized(row[key_col])
            if not key:
                continue
            entries.append({"key": key, "x_raw": row[x_col].strip(), "y_raw": row[y_col].strip(),
                            "row_number": row_number, "rule": rule})
        outer = csv_index[csv_path_rel].get("source_archive", "").split("!", 1)[0]
        by_outer.setdefault(outer, []).extend(entries)
    return by_outer


def resolve_scale(pair: dict, scales_by_outer: dict[str, list[dict]]) -> tuple[dict | None, str]:
    outer = pair.get("source_archive", "").split("!", 1)[0]
    candidates = []
    for entry in scales_by_outer.get(outer, []):
        rule = entry["rule"]
        if entry["key"] == image_key(pair.get("source_image_member", ""), rule["image_key_mode"]):
            candidates.append(entry)
    if not candidates:
        return None, "no_csv_row_matches_image_identifier"
    if len(candidates) != 1:
        return None, "multiple_scale_rows_match_image_identifier"
    entry = candidates[0]
    try:
        x_value, y_value = float(entry["x_raw"]), float(entry["y_raw"])
    except ValueError:
        return None, "scale_value_not_numeric"
    if not math.isfinite(x_value) or not math.isfinite(y_value) or x_value <= 0 or y_value <= 0:
        return None, "scale_missing_nonfinite_or_nonpositive"
    mode = entry["rule"]["scale_interpretation"]
    x_mm_px, y_mm_px = ((x_value, y_value) if mode == "mm_per_pixel"
                        else (1.0 / x_value, 1.0 / y_value))
    return {"horizontal_mm_per_pixel": x_mm_px,
            "vertical_mm_per_pixel": y_mm_px,
            "csv_row_number": entry["row_number"],
            "csv_output_path": entry["rule"]["csv_output_path"]}, "ok"


def measure_class(mask: np.ndarray, class_id: int, x_mm_per_pixel: float,
                  y_mm_per_pixel: float) -> dict | None:
    """Generic axis-aligned extents and area; not a clinical definition."""
    ys, xs = np.where(mask == class_id)
    if not len(xs):
        return None
    width_px = int(xs.max() - xs.min() + 1)
    height_px = int(ys.max() - ys.min() + 1)
    pixel_count = int(len(xs))
    return {
        "axis_aligned_width_px": width_px,
        "axis_aligned_height_px": height_px,
        "area_px2": pixel_count,
        "axis_aligned_width_mm": width_px * x_mm_per_pixel,
        "axis_aligned_height_mm": height_px * y_mm_per_pixel,
        "area_mm2": pixel_count * x_mm_per_pixel * y_mm_per_pixel,
    }


def measure_brain(mask: np.ndarray, x_mm_per_pixel: float, y_mm_per_pixel: float) -> dict | None:
    return measure_class(mask, CLASSES["Brain"], x_mm_per_pixel, y_mm_per_pixel)


def measure_csp(mask: np.ndarray, x_mm_per_pixel: float, y_mm_per_pixel: float) -> dict | None:
    return measure_class(mask, CLASSES["CSP"], x_mm_per_pixel, y_mm_per_pixel)


def measure_lateral_ventricles(mask: np.ndarray, x_mm_per_pixel: float,
                               y_mm_per_pixel: float) -> dict | None:
    return measure_class(mask, CLASSES["Lateral ventricles"],
                         x_mm_per_pixel, y_mm_per_pixel)


def structure_measurements(mask_path: Path, x_mm_per_pixel: float,
                           y_mm_per_pixel: float) -> dict:
    with Image.open(mask_path) as image:
        mask = np.asarray(image.convert("L"))
    return {
        "Brain": measure_brain(mask, x_mm_per_pixel, y_mm_per_pixel),
        "CSP": measure_csp(mask, x_mm_per_pixel, y_mm_per_pixel),
        "Lateral ventricles": measure_lateral_ventricles(mask, x_mm_per_pixel, y_mm_per_pixel),
    }


def resolve_pair(input_path: str, pairs: list[dict], processed: Path,
                 segmentation_dir: Path) -> tuple[dict | None, str]:
    path = Path(input_path).expanduser()
    resolved = path.resolve() if path.exists() else None
    candidates = []
    for pair in pairs:
        source = processed / pair.get("source_image_path", "")
        staged = segmentation_dir / pair.get("staged_image_path", "")
        if resolved and (source.resolve() == resolved or staged.resolve() == resolved):
            candidates.append(pair)
    if not candidates:
        basename = path.name.casefold()
        candidates = [pair for pair in pairs
                      if PurePosixPath(pair.get("source_image_member", "")).name.casefold() == basename]
    if len(candidates) == 1:
        return candidates[0], "ok"
    return None, "image_not_in_segmentation_manifest" if not candidates else "ambiguous_image_identity"


def mae_report(records: list[dict]) -> dict:
    report = {}
    for structure in CLASSES:
        samples = [row for row in records if row.get("ground_truth") and row.get("prediction")
                   and row["ground_truth"].get(structure) is not None
                   and row["prediction"].get(structure) is not None]
        width_errors = [abs(row["prediction"][structure]["axis_aligned_width_mm"] -
                            row["ground_truth"][structure]["axis_aligned_width_mm"]) for row in samples]
        height_errors = [abs(row["prediction"][structure]["axis_aligned_height_mm"] -
                             row["ground_truth"][structure]["axis_aligned_height_mm"]) for row in samples]
        both_absent = sum(1 for row in records if row.get("ground_truth") and row.get("prediction")
                          and row["ground_truth"].get(structure) is None
                          and row["prediction"].get(structure) is None)
        missing_prediction = sum(1 for row in records if row.get("ground_truth") and row.get("prediction")
                                 and row["ground_truth"].get(structure) is not None
                                 and row["prediction"].get(structure) is None)
        missing_ground_truth = sum(1 for row in records if row.get("ground_truth") and row.get("prediction")
                                  and row["ground_truth"].get(structure) is None
                                  and row["prediction"].get(structure) is not None)
        report[structure] = {
            "width_mae_mm": sum(width_errors) / len(width_errors) if width_errors else None,
            "height_mae_mm": sum(height_errors) / len(height_errors) if height_errors else None,
            "pooled_extent_mae_mm": (sum(width_errors + height_errors) / (len(width_errors) + len(height_errors))
                                      if width_errors or height_errors else None),
            "compared_images": len(samples),
            "both_masks_missing_structure": both_absent,
            "missing_from_prediction": missing_prediction,
            "missing_from_ground_truth": missing_ground_truth,
            "note": "MAE is null when there are no valid prediction/ground-truth pairs for this structure.",
        }
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="predictions.json created by src/predict_segmentation.py")
    parser.add_argument("--processed-dir", type=Path, default=root / "data" / "processed")
    parser.add_argument("--segmentation-dir", type=Path, default=root / "data" / "processed_segmentation")
    parser.add_argument("--scale-mapping", type=Path, default=root / "configs" / "pixel_scale_mapping.json")
    parser.add_argument("--split", choices=("test", "val", "train", "all"), default="test",
                        help="Ground-truth split used for error evaluation")
    parser.add_argument("--output", type=Path, default=root / "results" / "structure_measurements.json")
    args = parser.parse_args()

    config = json.loads(args.scale_mapping.read_text(encoding="utf-8"))
    rules = config.get("csv_rules", [])
    if not rules:
        raise ValueError("Add verified CSV rules to the scale mapping config after inspecting the CSVs.")
    with (args.processed_dir / "file_index.csv").open(newline="", encoding="utf-8") as handle:
        index_rows = list(csv.DictReader(handle))
    scales_by_outer = read_scale_rows(args.processed_dir, index_rows, rules)
    manifest_path = args.segmentation_dir / "pairs.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing segmentation source manifest: {manifest_path}")
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        pairs = list(csv.DictReader(handle))
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    results = []
    for prediction_record in predictions:
        pair, match_status = resolve_pair(prediction_record.get("input", ""), pairs,
                                          args.processed_dir, args.segmentation_dir)
        record = {"input": prediction_record.get("input"),
                  "predicted_mask": prediction_record.get("mask"),
                  "status": match_status}
        if not pair:
            record["measurement_status"] = "skipped_no_verified_image_identity"
            results.append(record)
            continue
        scale, scale_status = resolve_scale(pair, scales_by_outer)
        record["source_image_path"] = pair["source_image_path"]
        record["source_image_member"] = pair["source_image_member"]
        record["split"] = pair["split"]
        record["scale_status"] = scale_status
        if scale is None:
            record["measurement_status"] = "skipped_missing_or_ambiguous_scale"
            results.append(record)
            continue
        record["scale"] = scale
        prediction_path = Path(prediction_record.get("mask", ""))
        if not prediction_path.is_file():
            record["measurement_status"] = "skipped_missing_prediction_mask"
            results.append(record)
            continue
        record["prediction"] = structure_measurements(
            prediction_path, scale["horizontal_mm_per_pixel"], scale["vertical_mm_per_pixel"])
        include_gt = args.split == "all" or pair["split"] == args.split
        if include_gt:
            ground_truth_path = args.segmentation_dir / pair["staged_mask_path"]
            if ground_truth_path.is_file():
                record["ground_truth"] = structure_measurements(
                    ground_truth_path, scale["horizontal_mm_per_pixel"], scale["vertical_mm_per_pixel"])
            else:
                record["ground_truth_status"] = "missing_staged_mask"
        else:
            record["ground_truth_status"] = "outside_requested_split"
        record["measurement_status"] = "ok"
        results.append(record)

    compared = [record for record in results if record.get("ground_truth")]
    report = {
        "measurement_definition": config.get("measurement_definitions", {}),
        "results": results,
        "ground_truth_error_evaluation": {
            "split": args.split,
            "mae_mm": mae_report(compared),
            "annotation_note": "Errors measure agreement with approximate geometric annotation masks, not exact anatomical truth.",
        },
        "verification_notes": [
            "Verify the CSV image key, scale columns, units, and per-image row correspondence before use.",
            "Verify whether the intended anatomical measurement is represented by the reported axis-aligned extent; no BPD or head circumference is claimed.",
            "Area is reported in mm^2; MAE is reported for width and height extents in mm.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["ground_truth_error_evaluation"], indent=2))
    print(f"Measurement report saved to {args.output}")


if __name__ == "__main__":
    main()
