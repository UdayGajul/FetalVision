"""Shared paths, constants and helpers for FetalVision."""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data" / "fv"            # all derived data lives here
IMG_DIR = DATA / "images"              # 959x661 grayscale PNGs (copies of the resized dataset images)
MASK_DIR = DATA / "masks"              # indexed masks rendered from CVAT shapes (0..3)
ANN_PATH = DATA / "annotations.json"   # one record per image (split, plane, shapes, pixel size)
CACHE_PATH = DATA / "cache_320x224.npz"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"

PLANES = ["Trans-thalamic", "Trans-cerebellum", "Trans-ventricular"]
PLANE_SHORT = {"Trans-thalamic": "TT", "Trans-cerebellum": "TC", "Trans-ventricular": "TV"}
SEG_CLASSES = ["Background", "Brain", "CSP", "Lateral ventricles"]
STRUCTS = ["Brain", "CSP", "LV"]           # label names used in the CVAT export
STRUCT_LONG = {"Brain": "Brain (head ellipse)", "CSP": "Cavum septi pellucidi (CSP)", "LV": "Lateral ventricle (LV)"}
SEG_COLORS = np.array([[0, 0, 0], [230, 80, 60], [60, 200, 90], [70, 130, 255]], dtype=np.uint8)

IMG_W, IMG_H = 959, 661                  # dataset image size
IN_W, IN_H = 320, 224                    # network input size (W x H)
SEED = 2026


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_annotations() -> list[dict]:
    with open(ANN_PATH) as f:
        return json.load(f)["images"]


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ---------------------------------------------------------------- geometry
def ellipse_perimeter(a: float, b: float) -> float:
    """Ramanujan's second approximation for the perimeter of an ellipse with semi-axes a, b."""
    h = (a - b) ** 2 / (a + b) ** 2
    return math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))


def rotated_box_corners(xtl, ytl, xbr, ybr, rotation_deg) -> np.ndarray:
    """Corners of a CVAT box rotated clockwise (image coordinates) about its centre."""
    cx, cy = (xtl + xbr) / 2, (ytl + ybr) / 2
    w, h = xbr - xtl, ybr - ytl
    r = math.radians(rotation_deg)
    c, s = math.cos(r), math.sin(r)
    pts = []
    for dx, dy in [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]:
        pts.append((cx + dx * c - dy * s, cy + dx * s + dy * c))
    return np.array(pts, dtype=np.float32)


def ellipse_points(cx, cy, rx, ry, rotation_deg, n=360) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = np.deg2rad(rotation_deg)
    x = cx + rx * np.cos(t) * np.cos(r) - ry * np.sin(t) * np.sin(r)
    y = cy + rx * np.cos(t) * np.sin(r) + ry * np.sin(t) * np.cos(r)
    return np.stack([x, y], 1).astype(np.float32)


def render_mask(rec: dict, w: int = IMG_W, h: int = IMG_H) -> np.ndarray:
    """Indexed mask: 0 background, 1 brain ellipse, 2 CSP box, 3 LV box (boxes drawn over the ellipse)."""
    m = np.zeros((h, w), np.uint8)
    sx, sy = w / IMG_W, h / IMG_H
    for e in rec["ellipses"]:
        pts = ellipse_points(e["cx"], e["cy"], e["rx"], e["ry"], e["rotation"], 720)
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    for label, val in (("LV", 3), ("CSP", 2)):
        for b in rec["boxes"]:
            if b["label"] == label:
                pts = rotated_box_corners(b["xtl"], b["ytl"], b["xbr"], b["ybr"], b["rotation"])
                pts[:, 0] *= sx
                pts[:, 1] *= sy
                cv2.fillPoly(m, [np.round(pts).astype(np.int32)], val)
    return m


def gt_biometry(rec: dict) -> dict:
    """Ground-truth measurements derived directly from the annotated shapes and the CSV pixel size."""
    out = {}
    ps = rec.get("pixel_mm")
    if rec["ellipses"]:
        e = max(rec["ellipses"], key=lambda e: e["rx"] * e["ry"])
        a, b = max(e["rx"], e["ry"]), min(e["rx"], e["ry"])
        out["head_circ_px"] = ellipse_perimeter(a, b)
        out["head_major_px"] = 2 * a
        out["head_minor_px"] = 2 * b
        out["head_area_px"] = math.pi * a * b
    for lab in ("CSP", "LV"):
        bs = [b for b in rec["boxes"] if b["label"] == lab]
        if bs:
            b = max(bs, key=lambda b: (b["xbr"] - b["xtl"]) * (b["ybr"] - b["ytl"]))
            w, h = b["xbr"] - b["xtl"], b["ybr"] - b["ytl"]
            out[f"{lab}_length_px"] = max(w, h)
            out[f"{lab}_width_px"] = min(w, h)
    if ps:
        for k in list(out):
            if k.endswith("_px"):
                out[k[:-3] + "_mm"] = out[k] * ps ** (2 if "area" in k else 1)
    return out


def to_rgb_uint8(gray: np.ndarray) -> np.ndarray:
    if gray.ndim == 2:
        return np.stack([gray] * 3, -1)
    return gray


def overlay_mask(gray: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    rgb = to_rgb_uint8(gray).astype(np.float32)
    col = SEG_COLORS[mask].astype(np.float32)
    sel = mask > 0
    rgb[sel] = (1 - alpha) * rgb[sel] + alpha * col[sel]
    return rgb.clip(0, 255).astype(np.uint8)


def read_gray(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) not in ("0", "", "false", "False")
