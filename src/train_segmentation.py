#!/usr/bin/env python3
"""Train a compact four-class U-Net and save the best validation checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from segmentation_data import (CLASSES, IMAGE_SIZE, SEED, SegmentationDataset,
                               UNet, choose_device, metrics_from_confusion,
                               seed_everything, segmentation_loss,
                               update_confusion)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=root / "data" / "processed_segmentation")
    parser.add_argument("--model-out", type=Path, default=root / "models" / "unet_segmentation_best.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.image_size) < 1 or args.workers < 0:
        parser.error("epochs, batch-size and image-size must be positive; workers cannot be negative")
    if args.image_size % 8:
        parser.error("image-size must be divisible by 8 for this U-Net")

    seed_everything(args.seed)
    train_set = SegmentationDataset(args.dataset_dir, "train", args.image_size)
    val_set = SegmentationDataset(args.dataset_dir, "val", args.image_size)
    if not train_set or not val_set:
        raise ValueError("Training and validation splits must both contain indexed image/mask pairs.")
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, generator=generator)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers)
    device = choose_device()
    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_dice = -1.0
    history = []
    args.model_out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(images), masks)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * images.size(0)

        model.eval()
        confusion = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.int64)
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                confusion = update_confusion(confusion, model(images), masks)
        scores = metrics_from_confusion(confusion)
        val_dice = scores["mean_foreground"]["dice"]
        if val_dice is None:
            raise ValueError("Validation split has no foreground structures in ground truth.")
        record = {"epoch": epoch,
                  "train_loss": loss_total / len(train_set),
                  "validation": scores}
        history.append(record)
        print(json.dumps(record))
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({"model_state_dict": model.state_dict(),
                        "class_order": list(CLASSES),
                        "image_size": args.image_size,
                        "epoch": epoch,
                        "best_validation_mean_foreground_dice": best_dice,
                        "annotation_note": "Geometric annotations approximate structures; metrics are agreement with supplied masks."},
                       args.model_out)

    history_path = args.model_out.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"Best model saved to {args.model_out}")
    print(f"Training history saved to {history_path}")


if __name__ == "__main__":
    main()
