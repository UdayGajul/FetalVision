"""Self-supervised SimCLR pretraining of the ResNet encoder on UNLABELLED ultrasound images.

Pretraining images: every TRAIN-split image (Trans-thalamic/-cerebellum/-ventricular, the 'Diverse Fetal Head
Images' which carry no plane label, and the original-size images with no annotated counterpart). Labels are never
read. Validation/test patients are excluded so the later evaluation stays clean.

Ultrasound-specific views: random resized crop + rotation + flip, gain/contrast/gamma changes, speckle
(multiplicative) noise, blur and random sector-style masking.

  python src/ssl_pretrain.py --epochs 60 --name ssl_simclr            # from random init
  python src/ssl_pretrain.py --epochs 30 --init imagenet --name ssl_simclr_in   # domain-adaptive continuation
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from common import MODELS, device, save_json, seed_everything
from models import normalize
from train_lib import Data


def ssl_views(x, out_hw=(160, 224)):
    B, _, H, W = x.shape
    dev = x.device
    s = 0.45 + 0.55 * torch.rand(B, device=dev)                     # crop scale (fraction of side)
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(20)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    tx = (torch.rand(B, device=dev) * 2 - 1) * (1 - s)
    ty = (torch.rand(B, device=dev) * 2 - 1) * (1 - s)
    cos, sin = torch.cos(ang) * s, torch.sin(ang) * s
    aspect = W / H
    theta = torch.stack([torch.stack([cos * flip, -sin / aspect, tx], 1),
                         torch.stack([sin * aspect * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, *out_hw), align_corners=False)
    v = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.5
    b = (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.2
    g = torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.5)
    m = v.mean((2, 3), keepdim=True)
    v = ((v - m) * c + m + b).clamp(0, 1) ** g
    blur = torch.rand(B, 1, 1, 1, device=dev) < 0.5
    vb = F.avg_pool2d(F.pad(v, (2, 2, 2, 2), mode="replicate"), 5, 1)
    v = torch.where(blur, vb, v)
    speck = torch.rand(B, 1, 1, 1, device=dev) < 0.5
    v = torch.where(speck, v * (1 + torch.randn_like(v) * 0.2), v).clamp(0, 1)
    return v


class SimCLR(nn.Module):
    def __init__(self, backbone="resnet18", pretrained=False):
        super().__init__()
        self.encoder = timm.create_model(backbone, features_only=True, pretrained=pretrained, out_indices=(0, 1, 2, 3, 4))
        c = self.encoder.feature_info.channels()[-1]
        self.proj = nn.Sequential(nn.Linear(c, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Linear(512, 128))

    def embed(self, x):
        return self.encoder(normalize(x))[-1].mean((2, 3))

    def forward(self, x):
        return self.proj(self.embed(x))


def nt_xent(z1, z2, t=0.2):
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.t() / t
    n = z1.shape[0]
    sim.fill_diagonal_(-1e9)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


@torch.no_grad()
def knn_probe(model, data, dev, k=20):
    """kNN plane accuracy on the validation split using frozen SSL features (labels used only for this probe)."""
    model.eval()

    def emb(idx):
        out = []
        for i in range(0, len(idx), 64):
            x, *_ = data.batch(idx[i:i + 64], dev)
            out.append(F.normalize(model.embed(x), dim=1).cpu())
        return torch.cat(out)
    tr, va = data.idx("train", True), data.idx("val", True)
    a, b = emb(tr), emb(va)
    sim = b @ a.t()
    nn_idx = sim.topk(k, dim=1).indices
    votes = torch.from_numpy(data.plane[tr])[nn_idx]
    pred = torch.mode(votes, 1).values.numpy()
    return float((pred == data.plane[va]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--init", default="scratch")
    ap.add_argument("--name", default="ssl_simclr")
    ap.add_argument("--backbone", default="resnet18")
    a = ap.parse_args()
    seed_everything()
    dev = device()
    data = Data()
    tr_imgs = np.concatenate([data.images[data.idx("train")],
                              data.extras[data.extra_split == "train"]])
    print(f"SSL images (unlabelled, train split only): {len(tr_imgs)}")
    model = SimCLR(a.backbone, pretrained=(a.init == "imagenet")).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(tr_imgs) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    hist = []
    knn0 = knn_probe(model, data, dev)
    print(f"epoch 0 kNN val acc {knn0:.4f}")
    hist.append({"epoch": 0, "knn_val_acc": knn0})
    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        perm = np.random.permutation(len(tr_imgs))
        tot = 0
        nb = len(tr_imgs) // a.bs
        for i in range(nb):
            bi = np.sort(perm[i * a.bs:(i + 1) * a.bs])
            x = torch.from_numpy(tr_imgs[bi]).to(dev).float().div_(255).unsqueeze(1)
            loss = nt_xent(model(ssl_views(x)), model(ssl_views(x)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        h = {"epoch": ep, "loss": tot / nb, "time_s": time.time() - t0}
        if ep % 10 == 0 or ep == a.epochs:
            h["knn_val_acc"] = knn_probe(model, data, dev)
        hist.append(h)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in h.items()), flush=True)
    torch.save({"encoder": model.encoder.state_dict(), "config": vars(a), "history": hist}, MODELS / f"{a.name}.pt")
    save_json({"args": vars(a), "history": hist}, MODELS / f"{a.name}.history.json")
    print("saved", MODELS / f"{a.name}.pt")


if __name__ == "__main__":
    main()
