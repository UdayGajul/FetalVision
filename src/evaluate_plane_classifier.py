#!/usr/bin/env python3
"""Evaluate a saved plane classifier on the held-out test split by default."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from plane_data import (CLASSES, PlaneImageDataset, choose_device, make_model,
                        metrics_for, project_root, read_splits, transforms_for)


def main() -> None:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=root / "data" / "processed")
    parser.add_argument("--split-file", type=Path, default=root / "data" / "processed" / "splits.csv")
    parser.add_argument("--checkpoint", type=Path, default=root / "models" / "plane_resnet18_best.pt")
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=root / "results" / "plane_metrics.json")
    args = parser.parse_args()

    device = choose_device()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if checkpoint.get("class_order") != list(CLASSES):
        raise ValueError("Checkpoint class order does not match this classifier.")
    model = make_model().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    rows = [row for row in read_splits(args.split_file, args.processed_dir)
            if row["split"] == args.split]
    if not rows:
        raise ValueError(f"No samples assigned to {args.split!r} split.")
    loader = DataLoader(PlaneImageDataset(rows, args.processed_dir, transforms_for()),
                        batch_size=args.batch_size, shuffle=False, num_workers=0)
    truth, predicted = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            truth.extend(labels.tolist())
            predicted.extend(logits.argmax(1).cpu().tolist())
    report = metrics_for(truth, predicted)
    report["evaluated_split"] = args.split
    report["sample_count"] = len(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Metrics saved to {args.output}")


if __name__ == "__main__":
    main()
