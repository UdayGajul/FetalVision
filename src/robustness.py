"""Robustness to acquisition shifts (simulating different ultrasound machines / settings).

Corruptions are applied to the full-resolution 959x661 test images, then resized for the networks:
  speckle noise (multiplicative), Gaussian blur, brightness (gain), contrast, gamma, JPEG compression.
Metrics on the TEST split at 6 severities (0 = clean): plane accuracy and mean foreground Dice,
for the single-task models and the multi-task model.

  python src/robustness.py
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import torch

import plot_style  # noqa: F401
import matplotlib.pyplot as plt
from common import FIG, IMG_DIR, IN_H, IN_W, MODELS, RESULTS, device, read_gray, save_json
from models import build_from_ckpt
from plot_style import SERIES, TEXT2
from train_lib import Data, seg_scores

LEVELS = {
    "speckle noise (sigma)": [0, 0.1, 0.2, 0.3, 0.45, 0.6],
    "gaussian blur (sigma px)": [0, 1, 2, 3.5, 5, 8],
    "brightness (gain)": [1, 0.8, 0.6, 0.45, 0.3, 0.2],
    "contrast (factor)": [1, 0.8, 0.6, 0.45, 0.3, 0.2],
    "gamma": [1, 1.3, 1.6, 2.0, 2.5, 3.0],
    "JPEG quality": [100, 60, 40, 25, 15, 8],
}


def corrupt(g, kind, v, rng):
    x = g.astype(np.float32) / 255
    if kind.startswith("speckle"):
        x = x * (1 + rng.standard_normal(x.shape).astype(np.float32) * v)
    elif kind.startswith("gaussian"):
        if v > 0:
            x = cv2.GaussianBlur(x, (0, 0), v)
    elif kind.startswith("brightness"):
        x = x * v
    elif kind.startswith("contrast"):
        x = (x - x.mean()) * v + x.mean()
    elif kind == "gamma":
        x = np.clip(x, 0, 1) ** v
    elif kind.startswith("JPEG"):
        ok, enc = cv2.imencode(".jpg", (np.clip(x, 0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(v)])
        x = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


@torch.no_grad()
def evaluate(models, imgs, data, idx, labelled, dev):
    X = torch.from_numpy(np.stack(imgs)).float().div(255).unsqueeze(1)
    out = {}
    for name, m in models.items():
        logits, segs = [], []
        for i in range(0, len(X), 32):
            o = m(X[i:i + 32].to(dev))
            if "cls" in o:
                logits.append(o["cls"].cpu())
            if "seg" in o:
                segs.append(o["seg"].argmax(1).byte().cpu())
        r = {}
        if logits:
            pred = torch.cat(logits).argmax(1).numpy()
            r["accuracy"] = float((pred[labelled] == data.plane[idx][labelled]).mean())
        if segs:
            s = seg_scores(torch.cat(segs).numpy(), data.masks[idx])
            r["mean_dice"] = float(np.mean([v["dice"] for v in s.values()]))
            r["dice_brain"] = s[1]["dice"]
        out[name] = r
    return out


def main():
    dev = device()
    data = Data()
    idx = data.idx("test")
    labelled = data.plane[idx] >= 0
    models = {}
    for n in ("plane_cls", "seg_unet", "multitask"):
        if (MODELS / f"{n}.pt").exists():
            models[n] = build_from_ckpt(MODELS / f"{n}.pt")[0].to(dev)
    full = [read_gray(IMG_DIR / data.recs[i]["group"] / data.recs[i]["name"]) for i in idx]
    res = {}
    for kind, levels in LEVELS.items():
        res[kind] = []
        for v in levels:
            rng = np.random.default_rng(0)
            imgs = [cv2.resize(corrupt(g, kind, v, rng), (IN_W, IN_H), interpolation=cv2.INTER_AREA) for g in full]
            r = evaluate(models, imgs, data, idx, labelled, dev)
            res[kind].append({"level": v, **r})
            print(kind, v, json.dumps(r))
    save_json({"levels": LEVELS, "results": res,
               "note": "Test split; severity 0 = clean images. Same corrupted images for all models."},
              RESULTS / "robustness.json")
    fig, axs = plt.subplots(2, 6, figsize=(18, 6), sharey="row")
    lines = [("plane_cls", "accuracy", "single-task classifier", SERIES[0], "-"),
             ("multitask", "accuracy", "multi-task", SERIES[1], "-"),
             ("seg_unet", "mean_dice", "single-task U-Net", SERIES[0], "-"),
             ("multitask", "mean_dice", "multi-task", SERIES[1], "-")]
    for j, (kind, rows) in enumerate(res.items()):
        xs = list(range(len(rows)))
        for (m, met, lab, c, ls) in lines:
            if m in rows[0] and met in rows[0][m]:
                r = 0 if met == "accuracy" else 1
                axs[r, j].plot(xs, [row[m][met] for row in rows], color=c, ls=ls, marker="o", ms=5, label=lab)
        for r in (0, 1):
            axs[r, j].set_xticks(xs, [str(row["level"]) for row in rows], fontsize=8)
        axs[0, j].set_title(kind, fontsize=10)
        axs[1, j].set_xlabel("severity", fontsize=8, color=TEXT2)
    axs[0, 0].set_ylabel("Plane accuracy")
    axs[1, 0].set_ylabel("Mean foreground Dice")
    axs[0, 0].legend(fontsize=8)
    axs[1, 0].legend(fontsize=8)
    fig.suptitle("Robustness to simulated acquisition shifts (test split)", fontsize=12, fontweight="bold")
    fig.savefig(FIG / "robustness_curves.png")
    plt.close(fig)
    print("saved", FIG / "robustness_curves.png")


if __name__ == "__main__":
    main()
