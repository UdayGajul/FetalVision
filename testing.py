"""Simple test: run the trained plane classifier on a few test images."""

import csv
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from plane_data import CLASSES, choose_device, make_model, transforms_for  # noqa: E402

IMAGES_PER_CLASS = 3

# Pick the first few test-split images of each class.
picked = {name: [] for name in CLASSES}
with open(ROOT / "data/processed/splits.csv", newline="") as f:
    for row in csv.DictReader(f):
        if row["split"] == "test" and len(picked[row["label"]]) < IMAGES_PER_CLASS:
            picked[row["label"]].append(row["image_path"])

# Load the trained model.
device = choose_device()
checkpoint = torch.load(ROOT / "models/plane_resnet18_best.pt",
                        map_location=device, weights_only=False)
model = make_model().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
transform = transforms_for()

print(f"Device: {device}\n")
correct = total = 0
with torch.no_grad():
    for true_label, paths in picked.items():
        for rel_path in paths:
            with Image.open(ROOT / "data/processed" / rel_path) as img:
                x = transform(img.convert("RGB")).unsqueeze(0).to(device)
            probs = torch.softmax(model(x), dim=1)[0]
            pred = CLASSES[int(probs.argmax())]
            ok = pred == true_label
            correct += ok
            total += 1
            print(f"{'OK  ' if ok else 'MISS'} {Path(rel_path).name:40s} "
                  f"true={true_label:18s} pred={pred:18s} conf={probs.max():.3f}")

print(f"\nCorrect: {correct}/{total} ({100 * correct / total:.1f}%)")
