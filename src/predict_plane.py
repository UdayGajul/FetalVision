#!/usr/bin/env python3
"""Predict fetal plane classes for one image or all images in a directory."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from plane_data import (CLASSES, choose_device, make_model, project_root,
                        transforms_for)

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def main() -> None:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Image file or directory of images")
    parser.add_argument("--checkpoint", type=Path, default=root / "models" / "plane_resnet18_best.pt")
    parser.add_argument("--output", type=Path, help="Optional JSON output file")
    args = parser.parse_args()
    if not args.input.exists():
        raise SystemExit(f"Input does not exist: {args.input}")
    paths = ([args.input] if args.input.is_file() else
             sorted((p for p in args.input.rglob("*")
                     if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)))
    paths = [path for path in paths if path.suffix.lower() in IMAGE_EXTENSIONS]
    if not paths:
        raise SystemExit("No supported image files found.")

    device = choose_device()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if checkpoint.get("class_order") != list(CLASSES):
        raise ValueError("Checkpoint class order does not match this classifier.")
    model = make_model().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    transform = transforms_for()
    results = []
    with torch.no_grad():
        for path in paths:
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
            best = max(range(len(probabilities)), key=probabilities.__getitem__)
            results.append({
                "image": str(path),
                "predicted_plane": CLASSES[best],
                "confidence": probabilities[best],
                "probabilities": dict(zip(CLASSES, probabilities)),
            })
    rendered = json.dumps(results, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
