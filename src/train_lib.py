"""Data loading, GPU augmentation, losses and metrics shared by all trainers."""
from __future__ import annotations

import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from common import ANN_PATH, CACHE_PATH, PLANES, load_annotations

STRUCT_KEYS = ("Brain", "CSP", "LV")


class Data:
    """Everything in memory at network resolution (3832 x 224 x 320 uint8 ~ 275 MB)."""

    def __init__(self):
        z = np.load(CACHE_PATH)
        self.images = z["images"]
        self.masks = z["masks"]
        self.extras = z["extras"]
        self.ids = list(z["ids"])
        self.recs = load_annotations()
        assert [r["id"] for r in self.recs] == self.ids
        self.plane = np.array([PLANES.index(r["plane"]) if r["plane"] else -1 for r in self.recs])
        self.present = np.array([[r["present"][k] for k in STRUCT_KEYS] for r in self.recs], np.float32)
        self.split = np.array([r["split"] for r in self.recs])
        with open(ANN_PATH) as f:
            self.extra_split = np.array([e["split"] for e in json.load(f)["extras"]])

    def idx(self, split, labelled_plane_only=False):
        sel = self.split == split
        if labelled_plane_only:
            sel &= self.plane >= 0
        return np.nonzero(sel)[0]

    def batch(self, idx, dev):
        x = torch.from_numpy(self.images[idx]).to(dev).float().div_(255).unsqueeze(1)
        y = torch.from_numpy(self.masks[idx]).to(dev).long()
        p = torch.from_numpy(self.plane[idx]).to(dev).long()
        s = torch.from_numpy(self.present[idx]).to(dev)
        return x, y, p, s


def subsample_labelled(data: Data, idx: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Stratified-by-plane, grouped-by-patient subset of the training indices."""
    if frac >= 1:
        return idx
    rng = np.random.default_rng(seed)
    keep = []
    for c in range(len(PLANES)):
        cidx = idx[data.plane[idx] == c]
        pats = sorted({data.recs[i]["patient"] for i in cidx})
        rng.shuffle(pats)
        target = max(1, int(round(frac * len(cidx))))
        chosen, n = set(), 0
        for p in pats:
            if n >= target:
                break
            chosen.add(p)
            n += sum(1 for i in cidx if data.recs[i]["patient"] == p)
        keep += [i for i in cidx if data.recs[i]["patient"] in chosen]
    return np.array(sorted(keep))


# ---------------------------------------------------------------- augmentation (on device, batched)
def gpu_augment(x, y=None, strength=1.0):
    """Random affine + flip (image & mask) and ultrasound-style intensity changes (image only)."""
    B, _, H, W = x.shape
    dev = x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(15) * strength
    sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.15 * strength
    tx = (torch.rand(B, device=dev) * 2 - 1) * 0.08 * strength
    ty = (torch.rand(B, device=dev) * 2 - 1) * 0.08 * strength
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    aspect = W / H
    theta = torch.stack([torch.stack([cos * flip, -sin / aspect, tx], 1),
                         torch.stack([sin * aspect * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if y is not None:
        y = F.grid_sample(y[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()
    # intensity: contrast, brightness, gamma, speckle
    c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.25 * strength
    b = (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.1 * strength
    g = torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.3 * strength)
    m = x.mean((2, 3), keepdim=True)
    x = ((x - m) * c + m + b).clamp(0, 1) ** g
    speck = torch.rand(B, 1, 1, 1, device=dev) < 0.3
    noise = 1 + torch.randn_like(x) * 0.12 * strength
    x = torch.where(speck, x * noise, x).clamp(0, 1)
    return x, y


# ---------------------------------------------------------------- losses
def dice_loss(logits, y, n_classes=4, eps=1.0):
    p = logits.softmax(1)
    oh = F.one_hot(y, n_classes).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    d = (2 * inter + eps) / (den + eps)
    return 1 - d[1:].mean()


def seg_loss(logits, y):
    return F.cross_entropy(logits, y) + dice_loss(logits, y)


# ---------------------------------------------------------------- metrics
def seg_scores(pred: np.ndarray, gt: np.ndarray, n_classes=4) -> dict:
    """Per-class Dice/IoU. Per-image mean (images where GT or prediction contains the class) and global."""
    out = {}
    for c in range(1, n_classes):
        dices, ious = [], []
        gi = gs = gp = 0
        for p, g in zip(pred, gt):
            a, b = p == c, g == c
            sa, sb = a.sum(), b.sum()
            inter = (a & b).sum()
            gi += inter
            gs += sa
            gp += sb
            if sa + sb == 0:
                continue
            dices.append(2 * inter / (sa + sb))
            ious.append(inter / (sa + sb - inter))
        out[c] = {"dice": float(np.mean(dices)) if dices else None, "iou": float(np.mean(ious)) if ious else None,
                  "dice_global": float(2 * gi / max(gs + gp, 1)), "iou_global": float(gi / max(gs + gp - gi, 1)),
                  "n_images": len(dices)}
    return out


@torch.no_grad()
def predict(model, data: Data, idx, dev, bs=32, tta=False):
    model.eval()
    outs = {"cls": [], "seg": [], "pres": []}
    for i in range(0, len(idx), bs):
        x, *_ = data.batch(idx[i:i + bs], dev)
        o = model(x)
        if tta:
            of = model(torch.flip(x, [3]))
            for k in o:
                o[k] = (o[k] + (torch.flip(of[k], [3]) if k == "seg" else of[k])) / 2
        if "cls" in o:
            outs["cls"].append(o["cls"].float().cpu())
        if "seg" in o:
            outs["seg"].append(o["seg"].argmax(1).byte().cpu())
        if "pres" in o:
            outs["pres"].append(torch.sigmoid(o["pres"]).float().cpu())
    return {k: torch.cat(v).numpy() for k, v in outs.items() if v}
