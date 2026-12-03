#!/usr/bin/env python3
"""Evaluate a saved U-Net and report per-structure Dice and IoU."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from segmentation_data import (CLASSES, SegmentationDataset, UNet, choose_device,
                               dataset_metadata, metrics_from_confusion,
                               update_confusion)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=root / "data" / "processed_segmentation")
    parser.add_argument("--checkpoint", type=Path, default=root / "models" / "unet_segmentation_best.pt")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=root / "results" / "segmentation_metrics.json")
    args = parser.parse_args()
    device = choose_device()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if checkpoint.get("class_order") != list(CLASSES):
        raise ValueError("Checkpoint class order does not match the four-class segmentation task.")
    model = UNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    dataset = SegmentationDataset(args.dataset_dir, args.split, checkpoint["image_size"])
    if not dataset:
        raise ValueError(f"No pairs found in {args.split} split.")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    confusion = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.int64)
    with torch.no_grad():
        for images, masks in loader:
            confusion = update_confusion(confusion, model(images.to(device)), masks.to(device))
    report = {"split": args.split, "sample_count": len(dataset),
              "scores": metrics_from_confusion(confusion),
              "annotation_context": dataset_metadata(args.dataset_dir).get(
                  "annotation_interpretation",
                  "Dice/IoU measure agreement with the supplied geometric annotations."),
              "class_order": list(CLASSES)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
