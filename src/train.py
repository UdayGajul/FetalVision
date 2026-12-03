"""Unified trainer for the single-task and multi-task FetalNet models.

Examples
  python src/train.py --tasks cls --name plane_cls                       # single-task classifier
  python src/train.py --tasks seg --name seg_unet                        # single-task U-Net
  python src/train.py --tasks cls,seg,pres --name multitask              # shared-backbone multi-task model
  python src/train.py --tasks cls --init models/ssl_simclr.pt --frac 0.1 # label-efficiency run
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from common import MODELS, PLANES, device, save_json, seed_everything
from models import FetalNet, count_params
from train_lib import Data, gpu_augment, predict, seg_loss, seg_scores, subsample_labelled


def evaluate(model, data, idx, dev, tasks):
    out = predict(model, data, idx, dev)
    res = {}
    if "cls" in tasks:
        li = idx[data.plane[idx] >= 0]
        sel = data.plane[idx] >= 0
        pred = out["cls"][sel].argmax(1)
        y = data.plane[li]
        res["acc"] = float((pred == y).mean())
        res["f1"] = float(f1_score(y, pred, average="macro"))
    if "seg" in tasks:
        s = seg_scores(out["seg"], data.masks[idx])
        res["dice"] = {k: v["dice"] for k, v in s.items()}
        res["mean_dice"] = float(np.mean([v["dice"] for v in s.values()]))
    if "pres" in tasks:
        p = (out["pres"] > 0.5).astype(int)
        res["pres_acc"] = float((p == data.present[idx]).mean())
    score = np.mean([v for k, v in res.items() if k in ("f1", "mean_dice")])
    res["score"] = float(score)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="cls")
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--init", default="imagenet", help="imagenet | scratch | path to SSL checkpoint")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of labelled plane images (cls only)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    tasks = tuple(a.tasks.split(","))
    seed_everything(a.seed)
    dev = device()
    data = Data()

    model = FetalNet(tasks, backbone=a.backbone, pretrained=(a.init == "imagenet"), dropout=a.dropout)
    if a.init not in ("imagenet", "scratch"):
        sd = torch.load(a.init, map_location="cpu", weights_only=False)["encoder"]
        missing, unexpected = model.encoder.load_state_dict(sd, strict=False)
        print(f"loaded SSL encoder from {a.init}: missing={len(missing)} unexpected={len(unexpected)}")
    model.to(dev)

    cls_only = tasks == ("cls",)
    tr = data.idx("train", labelled_plane_only=cls_only)
    if a.frac < 1:
        tr = subsample_labelled(data, data.idx("train", True), a.frac, a.seed)
    va = data.idx("val", labelled_plane_only=cls_only)
    counts = np.bincount(data.plane[tr][data.plane[tr] >= 0], minlength=3).astype(float)
    cw = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    print(f"[{a.name}] tasks={tasks} init={a.init} train={len(tr)} val={len(va)} plane counts={counts.tolist()} "
          f"params={count_params(model) / 1e6:.2f}M device={dev}")

    enc_params = list(model.encoder.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    enc_lr = a.lr if a.init != "scratch" else a.lr * 3
    opt = torch.optim.AdamW([{"params": enc_params, "lr": enc_lr}, {"params": head_params, "lr": a.lr * 3}],
                            weight_decay=1e-4)
    steps_per_epoch = int(np.ceil(len(tr) / a.bs))
    total = a.epochs * steps_per_epoch
    warm = steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / total))))

    best, hist = -1, []
    path = MODELS / f"{a.name}.pt"
    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        perm = np.random.permutation(tr)
        tot = {"loss": 0.0}
        for i in range(0, len(perm), a.bs):
            bi = np.sort(perm[i:i + a.bs])
            x, y, p, s = data.batch(bi, dev)
            x, y = gpu_augment(x, y)
            out = model(x)
            loss = 0
            if "cls" in tasks and (p >= 0).any():
                l = F.cross_entropy(out["cls"], p, weight=cw, ignore_index=-1, label_smoothing=0.05)
                loss = loss + l
                tot["cls"] = tot.get("cls", 0) + l.item()
            if "seg" in tasks:
                l = seg_loss(out["seg"], y)
                loss = loss + l
                tot["seg"] = tot.get("seg", 0) + l.item()
            if "pres" in tasks:
                l = F.binary_cross_entropy_with_logits(out["pres"], s)
                loss = loss + 0.5 * l
                tot["pres"] = tot.get("pres", 0) + l.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot["loss"] += loss.item()
        tot = {k: v / steps_per_epoch for k, v in tot.items()}
        res = evaluate(model, data, va, dev, tasks)
        hist.append({"epoch": ep, "train": tot, "val": res, "time_s": time.time() - t0})
        improved = res["score"] > best
        if improved:
            best = res["score"]
            torch.save({"model": model.state_dict(), "config": {"tasks": tasks, "backbone": a.backbone,
                                                                 "dropout": a.dropout, "init": a.init, "frac": a.frac,
                                                                 "seed": a.seed},
                        "epoch": ep, "val": res}, path)
        if not a.quiet or ep == a.epochs:
            print(f"ep {ep:3d} {time.time() - t0:5.1f}s " + " ".join(f"{k}={v:.4f}" for k, v in tot.items()) +
                  " | val " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                                          if k != "dice"}) + (" *" if improved else ""), flush=True)
    save_json({"name": a.name, "args": vars(a), "history": hist, "best_val_score": best}, MODELS / f"{a.name}.history.json")
    print(f"best val score {best:.4f} -> {path}")


if __name__ == "__main__":
    main()
