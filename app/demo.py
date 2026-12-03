#!/usr/bin/env python3
"""Local Gradio demo integrating the project's saved fetal imaging models."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from measure_structures import (measure_brain, measure_csp, measure_lateral_ventricles,
                               read_scale_rows, resolve_scale)
from plane_data import CLASSES as PLANE_CLASSES
from plane_data import make_model as make_plane_model
from plane_data import transforms_for
from segmentation_data import (CLASSES as SEGMENTATION_CLASSES, IMAGE_SIZE,
                               UNet, letterbox)
from torchvision.transforms import functional as TF


def configured_path(environment_key: str, relative_default: str) -> Path:
    value = os.environ.get(environment_key)
    path = Path(value).expanduser() if value else ROOT / relative_default
    return path if path.is_absolute() else ROOT / path


DEVICE = torch.device("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")
PLANE_WEIGHTS = configured_path("FETALVISION_PLANE_WEIGHTS", "models/plane_resnet18_best.pt")
YOLO_WEIGHTS = configured_path("FETALVISION_YOLO_WEIGHTS",
                               "runs/fetal_yolo/train/weights/best.pt")
SEGMENTATION_WEIGHTS = configured_path("FETALVISION_SEGMENTATION_WEIGHTS",
                                       "models/unet_segmentation_best.pt")
SCALE_CONFIG = configured_path("FETALVISION_SCALE_CONFIG", "configs/pixel_scale_mapping.json")
PROCESSED_DIR = ROOT / "data" / "processed"


def load_plane_model():
    if not PLANE_WEIGHTS.is_file():
        return None, f"Unavailable: weights not found at {PLANE_WEIGHTS}"
    try:
        checkpoint = torch.load(PLANE_WEIGHTS, map_location=DEVICE, weights_only=False)
        if checkpoint.get("class_order") != list(PLANE_CLASSES):
            raise ValueError("checkpoint class order does not match plane_data.CLASSES")
        model = make_plane_model().to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model, f"Ready ({PLANE_WEIGHTS.relative_to(ROOT) if ROOT in PLANE_WEIGHTS.parents else PLANE_WEIGHTS})"
    except Exception as exc:
        return None, f"Unavailable: could not load weights ({exc})"


def load_yolo_model():
    if not YOLO_WEIGHTS.is_file():
        return None, f"Unavailable: weights not found at {YOLO_WEIGHTS}"
    try:
        model = YOLO(str(YOLO_WEIGHTS))
        names = model.names
        names = list(names.values()) if isinstance(names, dict) else list(names)
        normalized_names = {str(name).strip().casefold() for name in names}
        has_brain = "brain" in normalized_names
        has_csp = "csp" in normalized_names
        has_ventricles = bool(normalized_names & {"lv", "lateral ventricle", "lateral ventricles"})
        if not (has_brain and has_csp and has_ventricles):
            raise ValueError(f"checkpoint class names do not contain Brain, CSP, and Lateral ventricles: {names}")
        return model, f"Ready ({YOLO_WEIGHTS.relative_to(ROOT) if ROOT in YOLO_WEIGHTS.parents else YOLO_WEIGHTS})"
    except Exception as exc:
        return None, f"Unavailable: could not load weights ({exc})"


def load_segmentation_model():
    if not SEGMENTATION_WEIGHTS.is_file():
        return None, None, f"Unavailable: weights not found at {SEGMENTATION_WEIGHTS}"
    try:
        checkpoint = torch.load(SEGMENTATION_WEIGHTS, map_location=DEVICE, weights_only=False)
        if checkpoint.get("class_order") != list(SEGMENTATION_CLASSES):
            raise ValueError("checkpoint class order does not match segmentation_data.CLASSES")
        model = UNet().to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model, int(checkpoint.get("image_size", IMAGE_SIZE)), "Ready"
    except Exception as exc:
        return None, None, f"Unavailable: could not load weights ({exc})"


PLANE_MODEL, PLANE_STATUS = load_plane_model()
YOLO_MODEL, YOLO_STATUS = load_yolo_model()
SEGMENTATION_MODEL, SEGMENTATION_SIZE, SEGMENTATION_STATUS = load_segmentation_model()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_scale_for_image(image_path: Path):
    if not SCALE_CONFIG.is_file():
        return None, "Scale config is missing. Measurements unavailable."
    try:
        config = json.loads(SCALE_CONFIG.read_text(encoding="utf-8"))
        rules = config.get("csv_rules", [])
        if not rules:
            return None, "Scale mapping is not configured. Measurements unavailable."
        index_path = PROCESSED_DIR / "file_index.csv"
        if not index_path.is_file():
            return None, "Prepared file index is missing. Measurements unavailable."
        with index_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        try:
            uploaded_hash = sha256_file(image_path)
        except OSError:
            return None, "Could not read uploaded image for scale matching."
        candidates = []
        for row in rows:
            if row.get("status") != "extracted" or row.get("category") != "images":
                continue
            source = PROCESSED_DIR / row.get("output_path", "")
            if not source.is_file():
                continue
            try:
                if sha256_file(source) == uploaded_hash:
                    candidates.append(row)
            except OSError:
                continue
        if not candidates:
            return None, "Image does not exactly match an indexed dataset image; scale association is unavailable."
        scales_by_outer = read_scale_rows(PROCESSED_DIR, rows, rules)
        resolved = []
        failed_statuses = []
        for row in candidates:
            pair = {"source_archive": row.get("source_archive", ""),
                    "source_image_member": row.get("source_member", "")}
            scale, status = resolve_scale(pair, scales_by_outer)
            if scale is not None:
                resolved.append(scale)
            else:
                failed_statuses.append(status)
        if not resolved:
            # An exact image copy can be nested under a different source member
            # than the CSV's original image. Accept a basename fallback only if
            # it resolves to exactly one row across all configured CSV files.
            fallback_matches = {}
            for candidate in candidates:
                basename = Path(candidate.get("source_member", "")).name.casefold()
                for outer_archive, entries in scales_by_outer.items():
                    if not any(entry["key"] == basename for entry in entries):
                        continue
                    pair = {"source_archive": outer_archive,
                            "source_image_member": candidate.get("source_member", "")}
                    scale, _ = resolve_scale(pair, scales_by_outer)
                    if scale is not None:
                        key = (scale["csv_output_path"], scale["csv_row_number"])
                        fallback_matches[key] = scale
            if len(fallback_matches) != 1:
                detail = ", ".join(sorted(set(failed_statuses))) or "missing scale"
                if len(fallback_matches) > 1:
                    detail = "multiple CSV rows match the image basename"
                return None, f"No unique verified scale row matched the image ({detail})."
            resolved = list(fallback_matches.values())
            fallback_used = True
        else:
            fallback_used = False
        signatures = {(round(value["horizontal_mm_per_pixel"], 12),
                       round(value["vertical_mm_per_pixel"], 12)) for value in resolved}
        if len(signatures) != 1:
            return None, "Matching indexed copies have conflicting scales. Measurements unavailable."
        method = "unique CSV basename row" if fallback_used else "verified CSV row"
        return resolved[0], f"Scale matched by exact image-file SHA-256 and {method}."
    except Exception as exc:
        return None, f"Scale unavailable: {exc}"


def segment_image(image: Image.Image):
    width, height = image.size
    prepared = letterbox(image.convert("RGB"), SEGMENTATION_SIZE,
                         Image.Resampling.BILINEAR, (0, 0, 0))
    tensor = TF.to_tensor(prepared)
    tensor = TF.normalize(tensor, mean=(0.485, 0.456, 0.406),
                          std=(0.229, 0.224, 0.225)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        mask = SEGMENTATION_MODEL(tensor).argmax(1)[0].cpu().numpy().astype(np.uint8)
    scale = min(SEGMENTATION_SIZE / width, SEGMENTATION_SIZE / height)
    scaled_w, scaled_h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (SEGMENTATION_SIZE - scaled_w) // 2, (SEGMENTATION_SIZE - scaled_h) // 2
    mask_image = Image.fromarray(mask, mode="L").crop((left, top, left + scaled_w, top + scaled_h))
    mask_image = mask_image.resize((width, height), Image.Resampling.NEAREST)
    return np.asarray(mask_image)


SEGMENTATION_COLORS = {
    1: (255, 48, 48),
    2: (0, 255, 96),
    3: (32, 128, 255),
}
SEGMENTATION_NAMES = {1: "Brain", 2: "CSP", 3: "Lateral ventricles"}


def overlay_mask(image: Image.Image, mask: np.ndarray) -> tuple[Image.Image, dict]:
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    overlay = base.copy()
    pixels = {}
    total = int(mask.size)
    for class_id, color in SEGMENTATION_COLORS.items():
        selected = mask == class_id
        count = int(np.count_nonzero(selected))
        pixels[SEGMENTATION_NAMES[class_id]] = {
            "predicted_pixels": count,
            "image_percent": round(100.0 * count / total, 4) if total else 0.0,
        }
        if count:
            overlay[selected] = (0.35 * base[selected]
                                 + 0.65 * np.asarray(color, dtype=np.float32))
    rendered = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    # Keep a visible key even when the model predicts no pixels for a class.
    draw = ImageDraw.Draw(rendered, "RGBA")
    labels = ["Brain", "CSP", "Lateral ventricles"]
    font = ImageFont.load_default()
    x, y = 8, 8
    row_height = 20
    box_width = max(168, max(draw.textbbox((0, 0), label, font=font)[2]
                             for label in labels) + 42)
    draw.rounded_rectangle((4, 4, box_width, 8 + row_height * len(labels)),
                           radius=5, fill=(0, 0, 0, 190))
    for class_id, label in zip(SEGMENTATION_COLORS, labels):
        color = SEGMENTATION_COLORS[class_id]
        draw.rectangle((x, y + 4, x + 12, y + 16), fill=(*color, 255))
        draw.text((x + 18, y + 3), label, fill=(255, 255, 255, 255), font=font)
        y += row_height
    return rendered, pixels


def measurements(mask: np.ndarray, scale: dict | None):
    if scale is None:
        return {"status": "Unavailable: no verified image scale.", "structures": {}}
    x_scale = scale["horizontal_mm_per_pixel"]
    y_scale = scale["vertical_mm_per_pixel"]
    values = {
        "Brain": measure_brain(mask, x_scale, y_scale),
        "CSP": measure_csp(mask, x_scale, y_scale),
        "Lateral ventricles": measure_lateral_ventricles(mask, x_scale, y_scale),
    }
    return {"status": "Estimated generic geometric extents; not clinical measurements.",
            "scale": scale,
            "structures": values,
            "note": "Axis-aligned extents and area only. Definitions are not asserted to be BPD or head circumference."}


def predict(image_path: str | None, yolo_confidence: float = 0.10):
    if not image_path:
        return ("Upload an image to begin.", None, "Waiting for an image.", None,
                "Waiting for an image.", {"status": "Waiting for an image."})
    try:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
    except Exception as exc:
        return (f"Image could not be opened: {exc}", None, "Unavailable.", None,
                "Unavailable.", {"status": "Image could not be opened."})

    plane_text, detection_image, detection_status = "Unavailable.", None, YOLO_STATUS
    mask_overlay, segmentation_status = None, SEGMENTATION_STATUS
    measurement_result = {"status": "Unavailable: segmentation model or verified scale is missing."}

    if PLANE_MODEL is not None:
        try:
            tensor = transforms_for()(image).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                probabilities = torch.softmax(PLANE_MODEL(tensor), dim=1)[0].cpu().tolist()
            best = max(range(len(probabilities)), key=probabilities.__getitem__)
            plane_text = f"{PLANE_CLASSES[best]} ({probabilities[best]:.1%})"
        except Exception as exc:
            plane_text = f"Unavailable: prediction failed ({exc})"
    else:
        plane_text = PLANE_STATUS

    if YOLO_MODEL is not None:
        try:
            results = YOLO_MODEL.predict(source=image, conf=yolo_confidence,
                                         device=str(DEVICE), verbose=False)
            result = results[0]
            detection_image = Image.fromarray(result.plot()[:, :, ::-1].copy())
            boxes = result.boxes
            count = len(boxes) if boxes is not None else 0
            if count:
                per_class = {}
                for class_id in range(len(result.names)):
                    matching = (boxes.cls == class_id)
                    n = int(matching.sum().item())
                    if n:
                        confidences = boxes.conf[matching].detach().cpu().tolist()
                        per_class[str(result.names[class_id])] = {
                            "count": n,
                            "confidence_percent": [round(score * 100, 1) for score in confidences],
                        }
                detection_status = (
                    f"{count} detection(s) at confidence >= {yolo_confidence:.0%}. "
                    "Per-class counts and confidence percentages are shown below."
                )
            else:
                detection_status = (
                    f"Model loaded and ran, but found no boxes at confidence >= {yolo_confidence:.0%}. "
                    "This image may have no confident detections; lower the threshold or check the model."
                )
                per_class = {}
            detection_status += "\n" + json.dumps(per_class, indent=2)
        except Exception as exc:
            detection_status = f"Unavailable: prediction failed ({exc})"
    else:
        detection_status = YOLO_STATUS

    if SEGMENTATION_MODEL is not None:
        try:
            predicted_mask = segment_image(image)
            mask_overlay, class_coverage = overlay_mask(image, predicted_mask)
            segmentation_status = (
                "Overlay key: Brain red, CSP green, lateral ventricles blue. "
                "A class with 0 predicted pixels will not appear on the image.\n"
                + json.dumps(class_coverage, indent=2)
            )
            scale, scale_status = verified_scale_for_image(Path(image_path))
            measurement_result = measurements(predicted_mask, scale)
            if scale is None:
                measurement_result["status"] = f"Unavailable: {scale_status}"
            else:
                measurement_result["scale_status"] = scale_status
        except Exception as exc:
            segmentation_status = f"Unavailable: prediction failed ({exc})"
            measurement_result = {"status": "Unavailable because segmentation prediction failed."}
    else:
        segmentation_status = SEGMENTATION_STATUS

    return (plane_text, detection_image, detection_status, mask_overlay,
            segmentation_status, measurement_result)


def build_app():
    with gr.Blocks(title="FetalVision") as demo:
        gr.Markdown("# FetalVision\nLocal fetal ultrasound inference demo")
        gr.Markdown(
            f"Device: `{DEVICE}`. Models load from saved checkpoints at app startup. "
            "Measurements require an exact indexed dataset image with a unique verified scale row."
        )
        with gr.Accordion("Model and scale readiness", open=True):
            gr.Markdown(
                f"**Plane classifier:** {PLANE_STATUS}\n\n"
                f"**YOLO detector:** {YOLO_STATUS}\n\n"
                f"**Segmentation:** {SEGMENTATION_STATUS}\n\n"
                f"**Scale mapping:** {'Configured' if SCALE_CONFIG.is_file() else 'Unavailable: config file missing'}"
            )
        with gr.Row():
            input_image = gr.Image(type="filepath", label="Fetal ultrasound image")
            plane_output = gr.Textbox(label="Fetal plane")
        confidence_slider = gr.Slider(
            minimum=0.01, maximum=0.50, value=0.10, step=0.01,
            label="YOLO confidence threshold",
            info="Lower values show more candidate boxes and may add false positives.",
        )
        run_button = gr.Button("Analyze image", variant="primary")
        with gr.Row():
            detection_image = gr.Image(label="YOLO detections")
            mask_image = gr.Image(label="Segmentation overlay")
        with gr.Row():
            detection_status = gr.Textbox(label="Detection status")
            segmentation_status = gr.Textbox(label="Segmentation status")
        measurement_output = gr.JSON(label="Estimated measurements")
        run_button.click(
            predict,
            inputs=[input_image, confidence_slider],
            outputs=[plane_output, detection_image, detection_status,
                     mask_image, segmentation_status, measurement_output],
        )
    return demo


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", share=False)
