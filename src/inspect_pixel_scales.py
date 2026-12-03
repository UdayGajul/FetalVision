#!/usr/bin/env python3
"""Inspect indexed pixel-to-mm CSVs and propose image-row correspondences.

The report describes file contents without assigning column meanings or scale
units. Verify both before filling configs/pixel_scale_mapping.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path, PurePosixPath


def outer_archive(source: str) -> str:
    return source.split("!", 1)[0]


def read_csv(path: Path) -> tuple[str, list[list[str]], bool]:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        dialect = csv.Sniffer().sniff(raw[:8192], delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    try:
        has_header = csv.Sniffer().has_header(raw[:8192])
    except csv.Error:
        has_header = False
    rows = list(csv.reader(raw.splitlines(), delimiter=delimiter))
    return delimiter, rows, has_header


def matches_image(cell: str, source_member: str) -> list[str]:
    cell = cell.strip().replace("\\", "/").casefold()
    member = source_member.replace("\\", "/").casefold()
    basename = PurePosixPath(member).name
    stem = PurePosixPath(member).stem
    matches = []
    if cell and cell == member:
        matches.append("exact_member_path")
    if cell and cell == basename:
        matches.append("exact_basename")
    if cell and cell == stem:
        matches.append("exact_stem")
    return matches


def inspect(processed: Path, report_path: Path) -> dict:
    index = processed / "file_index.csv"
    if not index.is_file():
        raise FileNotFoundError(f"Missing preparation index: {index}")
    with index.open(newline="", encoding="utf-8") as handle:
        entries = list(csv.DictReader(handle))
    csv_entries = [row for row in entries if row.get("status") == "extracted"
                   and row.get("category") == "pixel_to_mm"
                   and PurePosixPath(row.get("output_path", "")).suffix.casefold() == ".csv"]
    image_entries = [row for row in entries if row.get("status") == "extracted"
                     and row.get("category") == "images"]
    csv_reports = []
    matched = []
    for csv_entry in csv_entries:
        csv_path = processed / csv_entry["output_path"]
        try:
            delimiter, rows, has_header = read_csv(csv_path)
        except OSError as exc:
            csv_reports.append({"csv_output_path": csv_entry["output_path"], "error": str(exc)})
            continue
        width_counts: dict[str, int] = {}
        for row in rows:
            width_counts[str(len(row))] = width_counts.get(str(len(row)), 0) + 1
        header = rows[0] if rows and has_header else None
        data_rows = rows[1:] if header else rows
        numeric_columns = []
        column_count = max((len(row) for row in data_rows), default=0)
        for column in range(column_count):
            values = [row[column].strip() for row in data_rows if len(row) > column and row[column].strip()]
            if values:
                try:
                    for value in values:
                        float(value)
                    numeric_columns.append(column)
                except ValueError:
                    pass
        csv_reports.append({
            "csv_output_path": csv_entry["output_path"],
            "source_archive": csv_entry.get("source_archive", ""),
            "source_member": csv_entry.get("source_member", ""),
            "delimiter_candidate": delimiter,
            "header_candidate": header,
            "header_detection_is_heuristic": True,
            "row_count_including_header": len(rows),
            "field_count_distribution": width_counts,
            "numeric_column_indices_candidate": numeric_columns,
            "sample_rows": rows[:8],
        })
        for image in image_entries:
            if outer_archive(image.get("source_archive", "")) != outer_archive(csv_entry.get("source_archive", "")):
                continue
            member = image.get("source_member", "")
            for row_number, row in enumerate(data_rows, start=2 if header else 1):
                hits = []
                for column, cell in enumerate(row):
                    kinds = matches_image(cell, member)
                    if kinds:
                        hits.append({"column_index": column, "cell": cell, "match_types": kinds})
                if hits:
                    matched.append({
                        "csv_output_path": csv_entry["output_path"],
                        "image_output_path": image.get("output_path", ""),
                        "image_source_member": member,
                        "csv_row_number": row_number,
                        "row_values": row,
                        "matching_cells": hits,
                        "status": "candidate_requires_verification",
                    })
    report = {
        "source_index": str(index.resolve()),
        "csv_count": len(csv_entries),
        "image_match_candidate_count": len(matched),
        "csv_files": csv_reports,
        "candidate_image_rows": matched,
        "notes": [
            "Header and delimiter detection are suggestions; verify against the actual CSV.",
            "Numeric columns are not assumed to be horizontal or vertical pixel scales.",
            "The dataset Readme says pixel sizes are in millimeters but does not specify column meanings or units per pixel.",
            "No scale is accepted for measurement until an explicit mapping config identifies the image key, x/y columns, and scale interpretation.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=root / "data" / "processed")
    parser.add_argument("--report", type=Path, default=root / "data" / "processed" / "pixel_scale_inspection.json")
    args = parser.parse_args()
    report = inspect(args.processed_dir, args.report)
    print(f"Inspected {report['csv_count']} pixel-scale CSV file(s); report: {args.report}")


if __name__ == "__main__":
    main()
