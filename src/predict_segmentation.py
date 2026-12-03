#!/usr/bin/env python3
"""Predict indexed segmentation masks for an image or a directory."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from segmentation_data import CLASSES, IMAGE_SIZE, UNet, choose_device, letterbox


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Image file or directory of images")
    parser.add_argument("--checkpoint", type=Path, default=root / "models" / "unet_segmentation_best.pt")
    parser.add_argument("--output-dir", type=Path, default=root / "results" / "segmentation_predictions")
    args = parser.parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input does not exist: {args.input}")
    inputs = ([args.input] if args.input.is_file() else sorted(
        path for path in args.input.rglob("*")
        if path.is_file() and path.suffix.lower() in {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}))
    inputs = [path for path in inputs if path.suffix.lower() in
              {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}]
    if not inputs:
        raise ValueError("No supported images found.")
    device = choose_device()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if checkpoint.get("class_order") != list(CLASSES):
        raise ValueError("Checkpoint class order does not match this segmentation task.")
    model = UNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    image_size = int(checkpoint.get("image_size", IMAGE_SIZE))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_rows = []
    with torch.no_grad():
        for index, path in enumerate(inputs):
            with Image.open(path) as source:
                original_size = source.size
                image = source.convert("RGB")
                image = letterbox(image, image_size, Image.Resampling.BILINEAR, (0, 0, 0))
                from torchvision.transforms import functional as TF
                tensor = TF.normalize(TF.to_tensor(image), mean=(0.485, 0.456, 0.406),
                                      std=(0.229, 0.224, 0.225)).unsqueeze(0).to(device)
            predicted = model(tensor).argmax(1)[0].to("cpu").numpy().astype(np.uint8)
            scale = min(image_size / original_size[0], image_size / original_size[1])
            resized_width = max(1, round(original_size[0] * scale))
            resized_height = max(1, round(original_size[1] * scale))
            left = (image_size - resized_width) // 2
            top = (image_size - resized_height) // 2
            cropped = Image.fromarray(predicted, mode="L").crop(
                (left, top, left + resized_width, top + resized_height))
            mask = cropped.resize(original_size, Image.Resampling.NEAREST)
            output_path = args.output_dir / f"{index:05d}_{path.stem}_mask.png"
            mask.save(output_path)
            result_rows.append({"input": str(path), "mask": str(output_path),
                                "class_ids": {name: class_id for class_id, name in enumerate(CLASSES)}})
    (args.output_dir / "predictions.json").write_text(json.dumps(result_rows, indent=2) + "\n",
                                                       encoding="utf-8")
    print(f"Saved {len(result_rows)} predicted masks under {args.output_dir}")


if __name__ == "__main__":
    main()
