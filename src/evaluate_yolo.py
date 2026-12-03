"""Evaluate the YOLO detector on the held-out test split: precision, recall, mAP@0.5, mAP@0.5:0.95 (overall + per class)."""
from __future__ import annotations

import shutil

from ultralytics import YOLO

from common import DATA, FIG, MODELS, RESULTS, ROOT, device, save_json


def main():
    model = YOLO(str(MODELS / "yolo_best.pt"))
    dev = "mps" if device().type == "mps" else "cpu"
    out = {}
    for split in ("val", "test"):
        m = model.val(data=str(DATA / "yolo" / "dataset.yaml"), split=split, imgsz=640, batch=16, device=dev,
                      project=str(ROOT / "runs" / "fetal_yolo"), name=f"eval_{split}", exist_ok=True, plots=True,
                      verbose=False)
        b = m.box
        per = {}
        for i, c in enumerate(m.ap_class_index):
            name = model.names[int(c)]
            p, r, ap50, ap = b.class_result(i)
            per[name] = {"precision": float(p), "recall": float(r), "map50": float(ap50), "map50_95": float(ap)}
        out[split] = {"precision": float(b.mp), "recall": float(b.mr), "map50": float(b.map50), "map50_95": float(b.map),
                      "per_class": per, "speed_ms": m.speed}
        print(split, {k: v for k, v in out[split].items() if k != "per_class"})
    out["note"] = ("Boxes are the axis-aligned bounds of the annotated ellipse (Brain) and rotated rectangles (CSP, LV). "
                   "Split is patient-grouped; test images never seen in training.")
    save_json(out, RESULTS / "yolo_metrics.json")
    FIG.mkdir(parents=True, exist_ok=True)
    d = ROOT / "runs" / "fetal_yolo"
    for src, dst in [(d / "eval_test" / "confusion_matrix_normalized.png", "yolo_confusion_matrix_test.png"),
                     (d / "eval_test" / "BoxPR_curve.png", "yolo_pr_curve_test.png"),
                     (d / "v2" / "results.png", "yolo_training_curves.png"),
                     (d / "eval_test" / "val_batch0_pred.jpg", "yolo_test_predictions.jpg")]:
        if src.exists():
            shutil.copy(src, FIG / dst)


if __name__ == "__main__":
    main()
