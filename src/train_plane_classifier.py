#!/usr/bin/env python3
"""Train a ResNet18 fetal plane classifier and save the best validation model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from plane_data import (CLASSES, SEED, PlaneImageDataset, choose_device,
                        create_splits, make_model, project_root, read_splits,
                        seed_everything, transforms_for)


def evaluate_loss(model, loader, criterion, device):
    model.eval()
    loss_total = 0.0
    truth, predicted = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_total += criterion(logits, labels).item() * labels.size(0)
            truth.extend(labels.cpu().tolist())
            predicted.extend(logits.argmax(1).cpu().tolist())
    average_loss = loss_total / max(len(loader.dataset), 1)
    score = f1_score(truth, predicted, labels=list(range(len(CLASSES))),
                     average="macro", zero_division=0)
    return average_loss, score


def main() -> None:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=root / "data" / "processed")
    parser.add_argument("--split-file", type=Path, default=root / "data" / "processed" / "splits.csv")
    parser.add_argument("--model-out", type=Path, default=root / "models" / "plane_resnet18_best.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=0,
                        help="Data loader workers; 0 is a conservative default on macOS.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch-size must be positive; workers cannot be negative")

    seed_everything(args.seed)
    if not args.split_file.exists():
        create_splits(args.processed_dir, args.split_file, args.seed)
    rows = read_splits(args.split_file, args.processed_dir)
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "validation"]
    if not train_rows or not val_rows:
        raise ValueError("Split file must contain both train and validation images.")
    train_loader = DataLoader(
        PlaneImageDataset(train_rows, args.processed_dir, transforms_for(True)),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        PlaneImageDataset(val_rows, args.processed_dir, transforms_for(False)),
        batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
    )

    device = choose_device()
    model = make_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_f1 = -1.0
    history = []
    args.model_out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * labels.size(0)
        val_loss, val_f1 = evaluate_loss(model, val_loader, criterion, device)
        epoch_info = {"epoch": epoch,
                      "train_loss": loss_total / len(train_loader.dataset),
                      "validation_loss": val_loss,
                      "validation_macro_f1": val_f1}
        history.append(epoch_info)
        print(json.dumps(epoch_info))
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_order": list(CLASSES),
                "seed": args.seed,
                "best_validation_macro_f1": best_f1,
                "epoch": epoch,
                "architecture": "resnet18",
                "weights": "random initialization (no pretrained download)",
            }, args.model_out)

    history_path = args.model_out.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"Best checkpoint saved to {args.model_out}")
    print(f"Training history saved to {history_path}")


if __name__ == "__main__":
    main()
