"""FetalVision inference pipeline (used by the evaluation scripts and the Gradio demo).

analyze(image) ->
  plane + calibrated MC-dropout confidence + uncertainty flag
  Grad-CAM heatmap of the plane classifier
  YOLO structure boxes
  U-Net segmentation (Brain / CSP / LV) + overlay
  head-ellipse biometry in mm (ellipse fitted to the predicted brain mask) + CSP/LV box sizes
  anatomical consistency check (plane vs structures found; YOLO vs segmentation)
  plane-quality score 0-100 with its components
  template report text
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from common import (DATA, IMG_H, IMG_W, IN_H, IN_W, MODELS, PLANES, RESULTS, SEG_CLASSES, ellipse_perimeter,
                    overlay_mask, device)
from models import build_from_ckpt, normalize

STRUCT_KEYS = ("Brain", "CSP", "LV")
CONFIG_PATH = RESULTS / "pipeline_config.json"   # temperature, uncertainty thresholds, priors (written by evaluate_all.py)


# ------------------------------------------------------------------ small utilities
def to_input(gray: np.ndarray, dev) -> torch.Tensor:
    g = cv2.resize(gray, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(g).float().div(255)[None, None].to(dev)


def standardize(gray: np.ndarray) -> np.ndarray:
    """Any upload -> 959x661 grayscale (the dataset's convention)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    if gray.shape != (IMG_H, IMG_W):
        gray = cv2.resize(gray, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return gray


def entropy(p, axis=-1):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis)


# ------------------------------------------------------------------ classifier: MC dropout + Grad-CAM
@torch.no_grad()
def mc_dropout_probs(model, x, T=1.0, n=30):
    """Returns mean probs (B,C), predictive entropy, mutual information (epistemic part)."""
    logits = model.mc_cls(x, n)                      # (n,B,C)
    p = torch.softmax(logits / T, -1).cpu().numpy()
    mean = p.mean(0)
    pe = entropy(mean)
    mi = pe - entropy(p).mean(0)
    return mean, pe, mi


def gradcam(model, x, target=None):
    """Grad-CAM on the last encoder stage. Returns (H,W) heatmap in [0,1] at input resolution."""
    model.eval()
    feats = model.encoder(normalize(x))
    f = feats[-1]
    f.retain_grad()
    logits = model.cls_head(f.mean((2, 3)))
    if target is None:
        target = int(logits.argmax(1))
    model.zero_grad(set_to_none=True)
    logits[0, target].backward()
    w = f.grad.mean((2, 3), keepdim=True)
    cam = F.relu((w * f).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    cam -= cam.min()
    return cam / (cam.max() + 1e-8), target


def cam_overlay(gray, cam):
    cam = cv2.resize(cam, (gray.shape[1], gray.shape[0]))
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    rgb = np.stack([gray] * 3, -1).astype(np.float32)
    return (0.55 * rgb + 0.45 * heat).clip(0, 255).astype(np.uint8)


# ------------------------------------------------------------------ segmentation post-processing + biometry
def largest_component(binary):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    if n <= 1:
        return np.zeros_like(binary, bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == k


def seg_full_res(logits: torch.Tensor) -> np.ndarray:
    """(1,4,h,w) logits -> 959x661 label map, brain = largest component with holes filled."""
    up = F.interpolate(logits.float(), size=(IMG_H, IMG_W), mode="bilinear", align_corners=False)
    lab = up.argmax(1)[0].cpu().numpy().astype(np.uint8)
    head = largest_component(lab > 0)
    lab[~head] = 0                                   # structures must lie inside the head region
    return lab


def fit_head_ellipse(lab: np.ndarray, min_area=2000):
    head = (lab > 0).astype(np.uint8)                # brain ellipse region (CSP/LV are drawn inside it)
    cs, _ = cv2.findContours(head, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area or len(c) < 20:
        return None
    (cx, cy), (d1, d2), ang = cv2.fitEllipse(c)
    a, b = max(d1, d2) / 2, min(d1, d2) / 2
    fitted = np.zeros_like(head)
    cv2.ellipse(fitted, ((cx, cy), (d1, d2), ang), 1, -1)
    inter = (fitted & head).sum()
    fit_iou = inter / max((fitted | head).sum(), 1)
    # fraction of the fitted ellipse that lies inside the image frame
    big = np.zeros((IMG_H + 400, IMG_W + 400), np.uint8)
    cv2.ellipse(big, ((cx + 200, cy + 200), (d1, d2), ang), 1, -1)
    in_frame = big[200:200 + IMG_H, 200:200 + IMG_W].sum() / max(big.sum(), 1)
    return {"cx": cx, "cy": cy, "a": a, "b": b, "angle": ang, "circ_px": ellipse_perimeter(a, b),
            "major_px": 2 * a, "minor_px": 2 * b, "fit_iou": float(fit_iou), "in_frame": float(in_frame),
            "box": ((cx, cy), (d1, d2), ang)}


def struct_box(lab, cls_id, min_area=30):
    m = largest_component(lab == cls_id)
    if m.sum() < min_area:
        return None
    pts = np.column_stack(np.nonzero(m)[::-1]).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    return {"cx": cx, "cy": cy, "length_px": max(w, h), "width_px": min(w, h), "area_px": int(m.sum()),
            "rect": ((cx, cy), (w, h), ang)}


def biometry(lab, pixel_mm=None):
    out = {"head": fit_head_ellipse(lab), "CSP": struct_box(lab, 2), "LV": struct_box(lab, 3)}
    if pixel_mm:
        if out["head"]:
            h = out["head"]
            h.update(circ_mm=h["circ_px"] * pixel_mm, major_mm=h["major_px"] * pixel_mm, minor_mm=h["minor_px"] * pixel_mm)
        for k in ("CSP", "LV"):
            if out[k]:
                out[k].update(length_mm=out[k]["length_px"] * pixel_mm, width_mm=out[k]["width_px"] * pixel_mm)
    return out


# ------------------------------------------------------------------ consistency + quality
def structure_likelihood(present: dict, priors: dict) -> dict:
    """P(observed CSP/LV pattern | plane) from training-label frequencies (Laplace-smoothed)."""
    out = {}
    for plane in PLANES:
        p = 1.0
        for s in ("CSP", "LV"):
            q = min(max(priors[plane][s], 0.01), 0.99)
            p *= q if present[s] else (1 - q)
        out[plane] = p
    return out


def consistency_check(plane, plane_probs, seg_present, yolo_present, priors):
    msgs, flags = [], []
    present = {s: bool(seg_present[s] or yolo_present.get(s, False)) for s in STRUCT_KEYS}
    lik = structure_likelihood(present, priors)
    z = sum(lik.values())
    post_struct = {k: v / z for k, v in lik.items()}
    best = max(post_struct, key=post_struct.get)
    # rules derived from training-label frequencies
    for s in ("CSP", "LV"):
        f = priors[plane][s]
        if present[s] and f < 0.05:
            flags.append("contradiction")
            msgs.append(f"{s} found, but it is annotated in only {100 * f:.1f}% of {plane} training images.")
        if not present[s] and f > 0.75:
            flags.append("warning")
            msgs.append(f"{s} not found, although {100 * f:.0f}% of {plane} training images have it annotated.")
    if not present["Brain"]:
        flags.append("contradiction")
        msgs.append("No head/brain region found - the image may not be a fetal head plane.")
    for s in STRUCT_KEYS:
        if s in yolo_present and bool(seg_present[s]) != bool(yolo_present[s]):
            flags.append("disagreement")
            msgs.append(f"{s}: detector says {'present' if yolo_present[s] else 'absent'}, segmentation says "
                        f"{'present' if seg_present[s] else 'absent'}.")
    if best != plane and post_struct[plane] < 0.15:
        flags.append("warning")
        msgs.append(f"Structure pattern fits {best} better than the predicted {plane} "
                    f"(P={post_struct[best]:.2f} vs {post_struct[plane]:.2f}).")
    status = "contradiction" if "contradiction" in flags else ("check" if flags else "consistent")
    if not msgs:
        msgs.append(f"Structures found ({', '.join(s for s in STRUCT_KEYS if present[s])}) are compatible with {plane}.")
    return {"status": status, "messages": msgs, "struct_plane_posterior": post_struct,
            "structure_compat": float(lik[plane] / max(lik.values()))}


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def quality_score(conf_norm, compat, head, sharp, cfg):
    """0-100 plane-quality score. Components each in [0,1]."""
    comps = {"classifier_certainty": float(conf_norm), "structure_plane_consistency": float(compat)}
    if head is None:
        comps["head_ellipse_fit"] = 0.0
        comps["head_in_frame"] = 0.0
    else:
        comps["head_ellipse_fit"] = float(np.clip((head["fit_iou"] - 0.80) / 0.18, 0, 1))
        comps["head_in_frame"] = float(np.clip((head["in_frame"] - 0.80) / 0.2, 0, 1))
    lo, hi = cfg.get("sharp_p5", 50.0), cfg.get("sharp_p95", 800.0)
    comps["image_sharpness"] = float(np.clip((math.log(sharp + 1) - math.log(lo + 1)) / (math.log(hi + 1) - math.log(lo + 1)), 0, 1))
    w = {"classifier_certainty": 0.35, "structure_plane_consistency": 0.25, "head_ellipse_fit": 0.15,
         "head_in_frame": 0.15, "image_sharpness": 0.10}
    score = 100 * sum(w[k] * comps[k] for k in w)
    return float(score), comps


# ------------------------------------------------------------------ the pipeline
class Pipeline:
    def __init__(self, cls_ckpt=MODELS / "plane_cls.pt", seg_ckpt=MODELS / "seg_unet.pt",
                 yolo_ckpt=MODELS / "yolo_best.pt", mt_ckpt=MODELS / "multitask.pt", dev=None):
        self.dev = dev or device()
        self.status = {}
        self.cls = self._load(cls_ckpt, "classifier")
        self.seg = self._load(seg_ckpt, "segmentation")
        self.mt = self._load(mt_ckpt, "multitask")
        self.yolo = None
        if Path(yolo_ckpt).exists():
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(str(yolo_ckpt))
                self.status["yolo"] = f"loaded {Path(yolo_ckpt).name}"
            except Exception as e:  # pragma: no cover
                self.status["yolo"] = f"unavailable: {e}"
        else:
            self.status["yolo"] = "missing"
        self.cfg = json.load(open(CONFIG_PATH)) if CONFIG_PATH.exists() else {}
        if "priors" not in self.cfg:
            rep = json.load(open(DATA / "split_report.json"))
            self.cfg["priors"] = rep["presence_by_plane_train"]
        self.T = self.cfg.get("temperature", 1.0)

    def _load(self, path, name):
        if not Path(path).exists():
            self.status[name] = "missing"
            return None
        m, ck = build_from_ckpt(path)
        self.status[name] = f"loaded {Path(path).name} (epoch {ck.get('epoch')})"
        return m.to(self.dev).eval()

    def run_yolo(self, gray, conf=0.25):
        if self.yolo is None:
            return [], {}
        rgb = np.stack([gray] * 3, -1)
        r = self.yolo.predict(rgb, imgsz=640, conf=conf, verbose=False,
                              device="mps" if self.dev.type == "mps" else "cpu")[0]
        boxes = []
        for b in r.boxes:
            boxes.append({"label": self.yolo.names[int(b.cls)], "conf": float(b.conf),
                          "xyxy": [float(v) for v in b.xyxy[0].tolist()]})
        pres = {s: any(b["label"] == s for b in boxes) for s in STRUCT_KEYS}
        return boxes, pres

    def analyze(self, image, pixel_mm=None, yolo_conf=0.25, mc_samples=30, use_multitask=False):
        gray = standardize(np.asarray(image))
        x = to_input(gray, self.dev)
        res = {"pixel_mm": pixel_mm}
        clsm = self.mt if (use_multitask and self.mt is not None) else self.cls
        segm = self.mt if (use_multitask and self.mt is not None) else self.seg
        # --- plane
        if clsm is not None:
            probs, pe, mi = mc_dropout_probs(clsm, x, self.T, mc_samples)
            p = probs[0]
            k = int(p.argmax())
            res["plane"] = PLANES[k]
            res["probs"] = {PLANES[i]: float(p[i]) for i in range(3)}
            res["confidence"] = float(p[k])
            res["entropy"] = float(pe[0])
            res["mutual_info"] = float(mi[0])
            thr = self.cfg.get("uncertainty", {})
            low = (p[k] < thr.get("conf_threshold", 0.7)) or (pe[0] > thr.get("entropy_threshold", 0.8))
            res["needs_review"] = bool(low)
            with torch.enable_grad():
                cam, _ = gradcam(clsm, x.clone().requires_grad_(False), k)
            res["gradcam"] = cam_overlay(gray, cam)
        # --- segmentation
        if segm is not None:
            with torch.no_grad():
                logits = segm(x)["seg"]
            lab = seg_full_res(logits)
            res["mask"] = lab
            res["seg_overlay"] = overlay_mask(gray, lab)
            res["seg_pixels"] = {SEG_CLASSES[c]: int((lab == c).sum()) for c in range(1, 4)}
            res["bio"] = biometry(lab, pixel_mm)
            seg_present = {"Brain": res["bio"]["head"] is not None, "CSP": res["bio"]["CSP"] is not None,
                           "LV": res["bio"]["LV"] is not None}
        else:
            seg_present = {s: False for s in STRUCT_KEYS}
        res["seg_present"] = seg_present
        # --- detection
        boxes, ypres = self.run_yolo(gray, yolo_conf)
        res["boxes"] = boxes
        res["yolo_present"] = ypres
        res["yolo_image"] = draw_boxes(gray, boxes)
        # --- consistency + quality
        if "plane" in res:
            res["consistency"] = consistency_check(res["plane"], res["probs"], seg_present, ypres, self.cfg["priors"])
            conf_norm = 1 - res["entropy"] / math.log(3)
            res["quality"], res["quality_components"] = quality_score(
                conf_norm, res["consistency"]["structure_compat"], res.get("bio", {}).get("head"), sharpness(gray), self.cfg)
        res["report"] = template_report(res)
        return res


def draw_boxes(gray, boxes):
    rgb = np.stack([gray] * 3, -1).copy()
    col = {"Brain": (230, 80, 60), "CSP": (60, 200, 90), "LV": (70, 130, 255)}
    for b in boxes:
        x0, y0, x1, y1 = map(int, b["xyxy"])
        c = col.get(b["label"], (255, 255, 0))
        cv2.rectangle(rgb, (x0, y0), (x1, y1), c, 2)
        cv2.putText(rgb, f"{b['label']} {b['conf']:.2f}", (x0 + 3, max(y0 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
    return rgb


def template_report(r):
    L = []
    if "plane" in r:
        L.append(f"Predicted plane: {r['plane']} (calibrated confidence {100 * r['confidence']:.1f}%"
                 f"{'; LOW CONFIDENCE - needs expert review' if r['needs_review'] else ''}).")
    found = [s for s in STRUCT_KEYS if r["seg_present"].get(s) or r["yolo_present"].get(s)]
    names = {"Brain": "head (brain) ellipse", "CSP": "cavum septi pellucidi (CSP)", "LV": "lateral ventricle (LV)"}
    L.append("Structures found: " + (", ".join(names[s] for s in found) if found else "none") + ".")
    bio = r.get("bio")
    if bio and bio["head"]:
        h = bio["head"]
        if r.get("pixel_mm"):
            L.append(f"Head-ellipse fit: circumference {h['circ_mm']:.0f} mm, long axis {h['major_mm']:.1f} mm, "
                     f"short axis {h['minor_mm']:.1f} mm (pixel spacing {r['pixel_mm']:.4f} mm/px).")
        else:
            L.append(f"Head-ellipse fit: circumference {h['circ_px']:.0f} px (no pixel spacing given, so no mm values).")
        for s in ("CSP", "LV"):
            if bio[s] and r.get("pixel_mm"):
                L.append(f"{s} region: {bio[s]['length_mm']:.1f} mm x {bio[s]['width_mm']:.1f} mm.")
    if "consistency" in r:
        L.append(f"Consistency check: {r['consistency']['status']}. " + " ".join(r["consistency"]["messages"]))
    if "quality" in r:
        L.append(f"Plane-quality score: {r['quality']:.0f}/100.")
    L.append("Automated measurements of annotated anatomy only; no clinical interpretation is given.")
    return " ".join(L)
