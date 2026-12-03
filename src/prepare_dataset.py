#!/usr/bin/env python3
"""Prepare the FetalVision archives while preserving source paths and provenance.

No annotation or CSV schema is interpreted. ZIP member paths and an index are
kept so files can be related to their original archive locations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
MAX_NESTED_DEPTH = 8


@dataclass
class Record:
    category: str
    output_path: str
    source_archive: str
    source_member: str
    status: str = "extracted"
    note: str = ""


def safe_parts(member_name: str) -> tuple[str, ...] | None:
    """Return safe POSIX ZIP path components, or None for unsafe names."""
    path = PurePosixPath(member_name)
    if path.is_absolute() or not path.parts or any(part in {"..", ""} for part in path.parts):
        return None
    # ZIP paths use forward slashes; reject Windows drive paths and backslashes too.
    if "\\" in member_name or ":" in path.parts[0]:
        return None
    return path.parts


def category_for(parts: tuple[str, ...], is_outer: bool) -> str:
    name = parts[-1]
    suffix = Path(name).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "images"
    # The supplied Readme describes a pixel-size CSV alongside the original
    # images in each plane archive. Preserve these outer-level CSVs separately;
    # CSV files inside format archives remain with labels, without parsing them.
    if is_outer and suffix == ".csv":
        return "pixel_to_mm"
    if suffix == ".zip":
        return "nested_archives"
    return "labels"


def output_file(root: Path, group: str, chain: tuple[str, ...],
                parts: tuple[str, ...], category: str) -> Path:
    # Retain archive nesting in destination paths to avoid collisions between
    # equal filenames from different format exports.
    destination = root / category / group
    for archive_member in chain:
        archive_parts = safe_parts(archive_member)
        if archive_parts is None:
            raise ValueError(f"Unsafe archive path in provenance chain: {archive_member}")
        for position, component in enumerate(archive_parts):
            is_archive_file = position == len(archive_parts) - 1 and component.casefold().endswith(".zip")
            destination /= Path(component).stem if is_archive_file else component
    for component in parts:
        destination /= component
    return destination


def extract_archive_bytes(data: bytes, root: Path, group: str,
                          chain: tuple[str, ...], records: list[Record],
                          *, depth: int = 0, is_outer: bool = False) -> None:
    if depth > MAX_NESTED_DEPTH:
        records.append(Record("", "", "!".join(chain), "", "skipped",
                              f"Nested archive depth exceeds {MAX_NESTED_DEPTH}"))
        return
    try:
        from io import BytesIO
        archive = ZipFile(BytesIO(data))
    except BadZipFile:
        records.append(Record("", "", "!".join(chain), "", "skipped",
                              "Invalid or unreadable ZIP archive"))
        return

    with archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            parts = safe_parts(member.filename)
            source = "!".join((*chain, member.filename))
            if parts is None:
                records.append(Record("", "", "!".join(chain), member.filename,
                                      "skipped", "Unsafe archive path"))
                continue
            category = category_for(parts, is_outer)
            try:
                payload = archive.read(member)
            except (BadZipFile, RuntimeError, OSError) as exc:
                records.append(Record(category, "", "!".join(chain), member.filename,
                                      "skipped", f"Could not read member: {exc}"))
                continue

            if parts[-1].lower().endswith(".zip"):
                if depth >= MAX_NESTED_DEPTH:
                    records.append(Record("", "", "!".join(chain), member.filename,
                                          "skipped", "Maximum nested archive depth reached"))
                else:
                    extract_archive_bytes(payload, root, group,
                                          (*chain, member.filename), records,
                                          depth=depth + 1, is_outer=False)
                continue

            destination = output_file(root, group, chain, parts, category)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                # Distinct or repeated archive members can normalize to the
                # same destination. Keep every member without overwriting.
                digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:10]
                base = destination.with_name(
                    f"{destination.stem}__{digest}{destination.suffix}")
                destination = base
                collision = 1
                while destination.exists():
                    destination = base.with_name(
                        f"{base.stem}__{collision}{base.suffix}")
                    collision += 1
            destination.write_bytes(payload)
            records.append(Record(category, destination.relative_to(root).as_posix(),
                                  "!".join(chain), member.filename))


def write_reports(root: Path, records: list[Record]) -> None:
    index_path = root / "file_index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()) if records
                                 else ["category", "output_path", "source_archive",
                                       "source_member", "status", "note"])
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)

    counts: dict[str, int] = {}
    statuses: dict[str, int] = {}
    for record in records:
        if record.status == "extracted":
            counts[record.category] = counts.get(record.category, 0) + 1
        else:
            statuses[record.status] = statuses.get(record.status, 0) + 1
    report = {
        "source_readme": "data/raw/Readme.txt",
        "source_archive_count": len({
            record.source_archive.split("!", 1)[0]
            for record in records if record.source_archive
        }),
        "extracted_file_counts": counts,
        "non_extracted_record_counts": statuses,
        "total_indexed_records": len(records),
        "notes": [
            "CSV contents and annotation schemas were not interpreted.",
            "Outer archive CSV files were placed under pixel_to_mm based on the supplied Readme.",
            "Other CSV files are retained under labels with their archive paths.",
            "Files are indexed by source archive and member path to preserve correspondence.",
            "The dataset Readme reports no predefined train/test splits.",
        ],
    }
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def prepare(raw_dir: Path, processed_dir: Path, *, overwrite: bool = False) -> None:
    raw_dir = raw_dir.expanduser().resolve()
    processed_dir = processed_dir.expanduser().resolve()
    if not raw_dir.is_dir():
        raise SystemExit(f"Raw data directory does not exist: {raw_dir}")
    if (processed_dir == raw_dir or raw_dir in processed_dir.parents
            or processed_dir in raw_dir.parents):
        raise ValueError(
            "Processed output must be outside data/raw and its parent directories; "
            "this prevents replacing or writing beside the original ZIP files."
        )
    if processed_dir.exists() and not processed_dir.is_dir():
        raise NotADirectoryError(f"Processed output path is not a directory: {processed_dir}")
    if processed_dir.exists() and any(processed_dir.iterdir()):
        if not overwrite:
            raise SystemExit(
                f"Output directory is not empty: {processed_dir}. "
                "Choose another output or pass --overwrite to replace its contents."
            )
        shutil.rmtree(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    records: list[Record] = []
    archives = sorted((p for p in raw_dir.iterdir()
                       if p.is_file() and p.suffix.lower() == ".zip"),
                      key=lambda p: p.name.lower())
    for path in archives:
        group = path.stem
        try:
            payload = path.read_bytes()
            extract_archive_bytes(payload, processed_dir, group, (path.name,), records,
                                  is_outer=True)
        except OSError as exc:
            records.append(Record("", "", path.name, "", "skipped", str(exc)))
    write_reports(processed_dir, records)
    print(f"Prepared {len(records)} indexed records under {processed_dir}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Extract dataset files into data/processed while preserving source provenance."
    )
    parser.add_argument("--raw-dir", type=Path, default=project_root / "data" / "raw")
    parser.add_argument("--output-dir", type=Path, default=project_root / "data" / "processed")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing contents in the output directory.")
    args = parser.parse_args()
    prepare(args.raw_dir, args.output_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
