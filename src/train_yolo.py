#!/usr/bin/env python3
"""Train a small Ultralytics YOLO detector on the generated dataset."""

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-yaml", type=Path, default=root / "data" / "processed_yolo" / "dataset.yaml")
    parser.add_argument("--config", type=Path, default=root / "configs" / "fetal_yolo.yaml")
    parser.add_argument("--output-dir", type=Path, default=root / "runs" / "fetal_yolo")
    parser.add_argument("--model", help="Override the configured model/checkpoint")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device", help="Defaults to MPS when available, otherwise CPU")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not args.dataset_yaml.is_file():
        raise FileNotFoundError("Dataset YAML is missing. Run src/prepare_yolo_dataset.py first.")
    import torch
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = YOLO(args.model or config.get("model", "yolo11n.pt"))
    model.train(
        data=str(args.dataset_yaml.resolve()),
        epochs=args.epochs or int(config.get("epochs", 50)),
        imgsz=int(config.get("imgsz", 640)),
        batch=args.batch or int(config.get("batch", 4)),
        workers=int(config.get("workers", 0)),
        device=device,
        patience=int(config.get("patience", 10)),
        seed=int(config.get("seed", 2026)),
        project=str(args.output_dir.resolve()),
        name="train",
        exist_ok=True,
        pretrained=True,
        deterministic=True,
        plots=True,
    )
    print(f"Training complete. Best weights are in {args.output_dir / 'train' / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
