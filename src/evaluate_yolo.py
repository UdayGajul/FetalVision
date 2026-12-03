#!/usr/bin/env python3
"""Evaluate YOLO precision, recall, and mAP on the held-out test split."""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=root / "runs" / "fetal_yolo" / "train" / "weights" / "best.pt")
    parser.add_argument("--dataset-yaml", type=Path, default=root / "data" / "processed_yolo" / "dataset.yaml")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=root / "results" / "yolo_metrics.json")
    args = parser.parse_args()
    model = YOLO(str(args.weights))
    result = model.val(data=str(args.dataset_yaml), split=args.split,
                       device=args.device, plots=True)
    box = result.box
    class_ids = [int(value) for value in getattr(box, "ap_class_index", [])]
    class_metrics = {}
    precision = getattr(box, "p", [])
    recall = getattr(box, "r", [])
    map50 = getattr(box, "ap50", [])
    map5095 = getattr(box, "maps", [])
    names = result.names
    for position, class_id in enumerate(class_ids):
        name = names[class_id] if isinstance(names, (list, tuple)) else names.get(class_id, str(class_id))
        class_metrics[str(name)] = {
            "precision": float(precision[position]),
            "recall": float(recall[position]),
            "map50": float(map50[position]),
            "map50_95": float(map5095[class_id]) if class_id < len(map5095) else None,
        }
    report = {
        "split": args.split,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "per_class": class_metrics,
        "note": "Per-class entries are present for classes with ground-truth instances in the evaluated split.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
