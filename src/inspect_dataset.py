#!/usr/bin/env python3
"""Inspect FetalVision dataset files without extracting or changing them."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def inspect_directory(raw_dir: Path) -> None:
    """Print files in the raw directory and member names in ZIP archives."""
    if not raw_dir.is_dir():
        raise SystemExit(f"Not a directory: {raw_dir}")

    entries = sorted(raw_dir.iterdir(), key=lambda path: path.name.lower())
    if not entries:
        print(f"No files found in {raw_dir}")
        return

    print(f"Raw dataset directory: {raw_dir}")
    for path in entries:
        if path.is_dir():
            print(f"\n[Directory] {path.name}/")
        elif path.suffix.lower() == ".zip":
            print(f"\n[ZIP archive] {path.name}")
            try:
                with ZipFile(path) as archive:
                    members = archive.infolist()
                    print(f"  Entries: {len(members)}")
                    for member in members:
                        suffix = "/" if member.is_dir() else ""
                        print(f"  {member.filename}{suffix}")
            except BadZipFile:
                print("  Could not read ZIP directory (invalid or incomplete archive).")
        elif path.is_file():
            print(f"[File] {path.name} ({path.stat().st_size} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="List raw dataset files and ZIP member names without extracting archives."
    )
    parser.add_argument(
        "raw_dir",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw",
        help="Directory containing the downloaded dataset (default: project data/raw).",
    )
    args = parser.parse_args()
    inspect_directory(args.raw_dir.expanduser())


if __name__ == "__main__":
    main()
