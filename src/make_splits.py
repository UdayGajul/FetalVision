#!/usr/bin/env python3
"""Create deterministic, duplicate-grouped train/validation/test assignments."""

import argparse
from pathlib import Path

from plane_data import SEED, create_splits, project_root


def main() -> None:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=root / "data" / "processed")
    parser.add_argument("--split-file", type=Path, default=root / "data" / "processed" / "splits.csv")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    rows = create_splits(args.processed_dir, args.split_file, args.seed)
    print(f"Wrote {len(rows)} image assignments to {args.split_file}")


if __name__ == "__main__":
    main()
