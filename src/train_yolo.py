"""Train the YOLO structure detector (Brain, CSP, LV) on the patient-grouped split.

  python src/train_yolo.py --epochs 40
Weights: runs/fetal_yolo/v2/weights/best.pt  (copied to models/yolo_best.pt)
"""
from __future__ import annotations

import argparse
import shutil

from ultralytics import YOLO

from common import DATA, MODELS, ROOT, device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "yolo11n.pt"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    try:
        model = YOLO(a.model)
    except Exception as e:  # offline or unknown model name -> local YOLO11n weights shipped with the project
        print(f"could not load {a.model} ({e}); falling back to yolo11n.pt")
        model = YOLO(str(ROOT / "yolo11n.pt"))
    dev = "mps" if device().type == "mps" else ("0" if device().type == "cuda" else "cpu")
    model.train(data=str(DATA / "yolo" / "dataset.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=2,
                device=dev, project=str(ROOT / "runs" / "fetal_yolo"), name="v2", exist_ok=True, seed=2026,
                patience=15, fliplr=0.5, degrees=10, mosaic=0.5, close_mosaic=5, plots=True, verbose=False)
    best = ROOT / "runs" / "fetal_yolo" / "v2" / "weights" / "best.pt"
    MODELS.mkdir(exist_ok=True)
    shutil.copy(best, MODELS / "yolo_best.pt")
    print("best weights ->", MODELS / "yolo_best.pt")


if __name__ == "__main__":
    main()
