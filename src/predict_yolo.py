#!/usr/bin/env python3
"""Run YOLO structure detection on an image, directory, or video source."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Image path, directory, or video path")
    parser.add_argument("--weights", type=Path, default=root / "runs" / "fetal_yolo" / "train" / "weights" / "best.pt")
    parser.add_argument("--output-dir", type=Path, default=root / "runs" / "fetal_yolo" / "predict")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if not Path(args.source).exists():
        raise FileNotFoundError(f"Prediction source does not exist: {args.source}")
    model = YOLO(str(args.weights))
    results = model.predict(source=args.source, conf=args.confidence,
                            device=args.device, save=True, save_txt=True,
                            project=str(args.output_dir.resolve()), name="predictions",
                            exist_ok=True)
    print(f"Processed {len(results)} input item(s); annotated results saved to {args.output_dir / 'predictions'}")


if __name__ == "__main__":
    main()
