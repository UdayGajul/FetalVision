"""Shared U-Net data, model, split, and metric helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

CLASSES = ("Background", "Brain", "CSP", "Lateral ventricles")
IMAGE_SIZE = 256
SEED = 2026


def letterbox(image: Image.Image, size: int, interpolation: Image.Resampling,
              fill: int | tuple[int, ...]):
    width, height = image.size
    scale = min(size / width, size / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = image.resize((new_width, new_height), interpolation)
    canvas = Image.new(image.mode, (size, size), fill)
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    canvas.paste(resized, (left, top))
    return canvas


class SegmentationDataset(Dataset):
    def __init__(self, root: Path, split: str, image_size: int = IMAGE_SIZE):
        self.root = root
        self.split = split
        image_dir = root / "images" / split
        mask_dir = root / "masks" / split
        self.pairs = []
        for image_path in sorted(image_dir.glob("*")):
            if not image_path.is_file():
                continue
            mask_path = mask_dir / f"{image_path.stem}.png"
            if mask_path.is_file():
                self.pairs.append((image_path, mask_path))
        self.image_size = image_size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = letterbox(image, self.image_size, Image.Resampling.BILINEAR, (0, 0, 0))
            image = TF.to_tensor(image)
            image = TF.normalize(image, mean=(0.485, 0.456, 0.406),
                                 std=(0.229, 0.224, 0.225))
        with Image.open(mask_path) as mask:
            mask = mask.convert("L")
            mask = letterbox(mask, self.image_size, Image.Resampling.NEAREST, 0)
            target = torch.from_numpy(np.asarray(mask, dtype=np.uint8).copy()).long()
        if target.numel() and (target.min() < 0 or target.max() >= len(CLASSES)):
            raise ValueError(f"Mask class ID out of range in {mask_path}")
        return image, target


class ConvBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels), nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    def __init__(self, classes: int = len(CLASSES), base_channels: int = 16):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = ConvBlock(3, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.bridge = ConvBlock(base_channels * 4, base_channels * 8)
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 2, stride=2)
        self.dec3 = ConvBlock(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)
        self.output = nn.Conv2d(base_channels, classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        bridge = self.bridge(self.pool(e3))
        d3 = self.dec3(torch.cat((self.up3(bridge), e3), dim=1))
        d2 = self.dec2(torch.cat((self.up2(d3), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))
        return self.output(d1)


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def segmentation_loss(logits, target):
    ce = nn.functional.cross_entropy(logits, target)
    probabilities = torch.softmax(logits, dim=1)
    one_hot = nn.functional.one_hot(target, num_classes=len(CLASSES)).permute(0, 3, 1, 2).float()
    intersection = (probabilities[:, 1:] * one_hot[:, 1:]).sum(dim=(0, 2, 3))
    denominator = probabilities[:, 1:].sum(dim=(0, 2, 3)) + one_hot[:, 1:].sum(dim=(0, 2, 3))
    dice_loss = 1.0 - ((2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()
    return ce + dice_loss


def update_confusion(confusion: torch.Tensor, logits: torch.Tensor,
                     target: torch.Tensor) -> torch.Tensor:
    prediction = logits.argmax(dim=1).reshape(-1).to("cpu")
    target = target.reshape(-1).to("cpu")
    valid = (target >= 0) & (target < len(CLASSES))
    encoded = target[valid] * len(CLASSES) + prediction[valid]
    counts = torch.bincount(encoded, minlength=len(CLASSES) ** 2)
    return confusion + counts.reshape(len(CLASSES), len(CLASSES))


def metrics_from_confusion(confusion: torch.Tensor) -> dict:
    confusion = confusion.to(torch.float64)
    result = {}
    for class_id in range(1, len(CLASSES)):
        tp = confusion[class_id, class_id]
        fp = confusion[:, class_id].sum() - tp
        fn = confusion[class_id, :].sum() - tp
        denominator = 2 * tp + fp + fn
        union = tp + fp + fn
        dice = float((2 * tp / denominator).item()) if denominator.item() else None
        iou = float((tp / union).item()) if union.item() else None
        result[CLASSES[class_id]] = {"dice": dice, "iou": iou,
                                     "ground_truth_pixels": int(confusion[class_id, :].sum().item())}
    result["mean_foreground"] = {
        "dice": float(np.mean([v["dice"] for k, v in result.items()
                               if k != "mean_foreground" and v["dice"] is not None]))
                 if any(v["dice"] is not None for k, v in result.items() if k != "mean_foreground") else None,
        "iou": float(np.mean([v["iou"] for k, v in result.items()
                              if k != "mean_foreground" and v["iou"] is not None]))
                if any(v["iou"] is not None for k, v in result.items() if k != "mean_foreground") else None,
    }
    result["note"] = "A structure absent from both prediction and ground truth has undefined Dice/IoU (null)."
    return result


def dataset_metadata(root: Path) -> dict:
    path = root / "dataset_report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
