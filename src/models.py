"""FetalNet: one ResNet encoder with optional heads.

tasks = {"cls"}               -> single-task plane classifier
tasks = {"seg"}               -> single-task U-Net (same encoder)
tasks = {"cls", "seg", "pres"} -> multi-task model (shared encoder; plane, segmentation, structure presence)
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalize(x: torch.Tensor) -> torch.Tensor:
    """x: (B,1,H,W) in [0,1] -> ImageNet-normalised 3-channel tensor."""
    x = x.expand(-1, 3, -1, -1)
    return (x - MEAN.to(x.device, x.dtype)) / STD.to(x.device, x.dtype)


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNetDecoder(nn.Module):
    def __init__(self, enc_ch, n_classes=4, dec_ch=(256, 128, 64, 32, 16)):
        super().__init__()
        # enc_ch: channels at strides 2,4,8,16,32
        skips = list(enc_ch[:-1])[::-1] + [0]          # 16,8,4,2,(full)
        cin = enc_ch[-1]
        self.blocks = nn.ModuleList()
        for s, c in zip(skips, dec_ch):
            self.blocks.append(ConvBlock(cin + s, c))
            cin = c
        self.head = nn.Conv2d(cin, n_classes, 1)

    def forward(self, feats):
        x = feats[-1]
        skips = feats[:-1][::-1] + [None]
        for blk, s in zip(self.blocks, skips):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            if s is not None:
                if s.shape[-2:] != x.shape[-2:]:
                    x = F.interpolate(x, size=s.shape[-2:], mode="nearest")
                x = torch.cat([x, s], 1)
            x = blk(x)
        return self.head(x)


class FetalNet(nn.Module):
    def __init__(self, tasks=("cls",), backbone="resnet18", pretrained=True, n_planes=3, n_seg=4, n_struct=3,
                 dropout=0.3):
        super().__init__()
        self.tasks = tuple(sorted(tasks))
        self.backbone = backbone
        self.encoder = timm.create_model(backbone, features_only=True, pretrained=pretrained, out_indices=(0, 1, 2, 3, 4))
        ch = self.encoder.feature_info.channels()
        self.dropout = nn.Dropout(dropout)
        if "cls" in tasks:
            self.cls_head = nn.Linear(ch[-1], n_planes)
        if "pres" in tasks:
            self.pres_head = nn.Linear(ch[-1], n_struct)
        if "seg" in tasks:
            self.decoder = UNetDecoder(ch, n_seg)

    def forward(self, x, return_feats=False):
        """x: (B,1,H,W) in [0,1]."""
        feats = self.encoder(normalize(x))
        out = {}
        pooled = feats[-1].mean((2, 3))
        if "cls" in self.tasks:
            out["cls"] = self.cls_head(self.dropout(pooled))
        if "pres" in self.tasks:
            out["pres"] = self.pres_head(self.dropout(pooled))
        if "seg" in self.tasks:
            out["seg"] = self.decoder(feats)
        if return_feats:
            out["feats"] = feats
        return out

    def mc_cls(self, x, n=20):
        """MC-dropout: one encoder pass, n stochastic passes through the dropout + head."""
        feats = self.encoder(normalize(x))
        pooled = feats[-1].mean((2, 3))
        drop = nn.functional.dropout
        logits = torch.stack([self.cls_head(drop(pooled, self.dropout.p, training=True)) for _ in range(n)], 0)
        return logits  # (n,B,C)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def build_from_ckpt(path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    cfg = ck["config"]
    m = FetalNet(tasks=cfg["tasks"], backbone=cfg.get("backbone", "resnet18"), pretrained=False,
                 dropout=cfg.get("dropout", 0.3))
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck
