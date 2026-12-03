"""Evaluate the label-efficiency runs (models/le/le_<init>_<frac>.pt) on the TEST split and plot the curves.

Runs are produced by (see work/queue.txt / README):
  python src/ssl_pretrain.py --epochs 60 --name ssl_simclr
  python src/train.py --tasks cls --name le/le_<init>_<frac> --init <scratch|imagenet|models/ssl_simclr.pt> --frac <f> ...

  python src/label_efficiency.py
"""
from __future__ import annotations

import json

import numpy as np
import torch
from sklearn.metrics import f1_score

import plot_style  # noqa: F401
import matplotlib.pyplot as plt
from common import FIG, MODELS, RESULTS, device, save_json
from models import build_from_ckpt
from plot_style import SERIES, TEXT2
from train_lib import Data, predict, subsample_labelled

INITS = [("scratch", "Random init (from scratch)"), ("ssl", "SimCLR on unlabelled ultrasound (ours)"),
         ("imagenet", "ImageNet-pretrained"), ("sslin", "ImageNet + SimCLR on ultrasound")]
FRACS = [0.1, 0.25, 0.5, 1.0]


def main():
    dev = device()
    data = Data()
    te = data.idx("test", True)
    y = data.plane[te]
    n_tr = len(data.idx("train", True))
    res = {}
    for init, _ in INITS:
        for f in FRACS:
            p = MODELS / "le" / f"le_{init}_{f}.pt"
            if not p.exists():
                continue
            m, ck = build_from_ckpt(p)
            pred = predict(m.to(dev), data, te, dev)["cls"].argmax(1)
            n_lab = len(subsample_labelled(data, data.idx("train", True), f, ck["config"]["seed"])) if f < 1 else n_tr
            res.setdefault(init, {})[str(f)] = {"accuracy": float((pred == y).mean()),
                                               "f1_macro": float(f1_score(y, pred, average="macro")),
                                               "n_labelled_train": n_lab, "best_epoch": ck["epoch"]}
            print(init, f, res[init][str(f)])
    ssl_hist = MODELS / "ssl_simclr.history.json"
    out = {"results": res, "test_n": int(len(te)),
           "ssl_knn_probe": json.load(open(ssl_hist))["history"] if ssl_hist.exists() else None,
           "note": "Same patient-grouped split; label subsets are patient-grouped and stratified by plane; "
                   "one seed per point; epochs 45/30/20/15 for 10/25/50/100% so every run sees a similar number of steps."}
    save_json(out, RESULTS / "label_efficiency.json")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for (init, lab), c in zip(INITS, SERIES):
        if init not in res:
            continue
        fs = [f for f in FRACS if str(f) in res[init]]
        for ax, met in zip(axs, ("accuracy", "f1_macro")):
            ax.plot([100 * f for f in fs], [res[init][str(f)][met] for f in fs], marker="o", color=c, label=lab)
    for ax, t in zip(axs, ("Plane accuracy (test)", "Plane macro-F1 (test)")):
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100], ["10%", "25%", "50%", "100%"])
        ax.set_xlabel("Labelled training images used")
        ax.set_title(t)
    axs[0].legend(fontsize=8)
    fig.savefig(FIG / "label_efficiency.png")
    plt.close(fig)
    if out["ssl_knn_probe"]:
        h = [x for x in out["ssl_knn_probe"] if "knn_val_acc" in x]
        fig, ax = plt.subplots(figsize=(4.8, 3.4))
        ax.plot([x["epoch"] for x in h], [x["knn_val_acc"] for x in h], marker="o", color=SERIES[1])
        ax.set_xlabel("SimCLR epoch")
        ax.set_ylabel("kNN plane accuracy (val)")
        ax.set_title("SSL features learn plane structure\nwithout any labels")
        fig.savefig(FIG / "ssl_knn_probe.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
