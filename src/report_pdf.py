"""Per-image structured PDF report (used by the demo's download button)."""
from __future__ import annotations

import datetime as dt
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fpdf import FPDF


def _img(pdf, arr, x, y, w, caption):
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        cv2.imwrite(f.name, cv2.cvtColor(np.asarray(arr), cv2.COLOR_RGB2BGR) if np.asarray(arr).ndim == 3 else np.asarray(arr))
        h = w * arr.shape[0] / arr.shape[1]
        pdf.image(f.name, x=x, y=y, w=w)
    pdf.set_xy(x, y + h + 1)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(w, 4, caption, align="C")
    pdf.set_text_color(0, 0, 0)
    return h


def _safe(s: str) -> str:
    return (s.replace("–", "-").replace("—", "-").replace("±", "+/-").replace("≤", "<=")
             .encode("latin-1", "replace").decode("latin-1"))


def build_pdf(res: dict, image_name: str, out_path: str | Path, vlm_text: str | None = None) -> str:
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, 12)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 8, "FetalVision - automated fetal head ultrasound report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(0, 5, _safe(f"Image: {image_name}   |   Generated: {dt.datetime.now():%Y-%m-%d %H:%M}   |   Research prototype, not for clinical use"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    y0 = pdf.get_y() + 3
    w = 60
    h = _img(pdf, res["seg_overlay"], 10, y0, w, "Segmentation (brain / CSP / LV)") if "seg_overlay" in res else 0
    if "gradcam" in res:
        _img(pdf, res["gradcam"], 75, y0, w, "Grad-CAM (plane classifier)")
    if "yolo_image" in res:
        _img(pdf, res["yolo_image"], 140, y0, w, "YOLO detections")
    pdf.set_xy(10, y0 + h + 8)

    def section(t):
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 6, t, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9.5)

    def row(k, v):
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(62, 5.5, _safe(k))
        pdf.set_font("Helvetica", "", 9.5)
        pdf.multi_cell(0, 5.5, _safe(str(v)), new_x="LMARGIN", new_y="NEXT")

    section("1. Standard plane")
    if "plane" in res:
        row("Predicted plane", f"{res['plane']}")
        row("Calibrated confidence", f"{100 * res['confidence']:.1f}%  (MC-dropout, 30 samples)")
        row("Class probabilities", ", ".join(f"{k}: {100 * v:.1f}%" for k, v in res["probs"].items()))
        row("Uncertainty flag", "LOW CONFIDENCE - needs expert review" if res["needs_review"] else "confident")
    section("2. Structures")
    for s in ("Brain", "CSP", "LV"):
        row(s, f"segmentation: {'found' if res['seg_present'].get(s) else 'not found'};  detector: "
               f"{'found' if res['yolo_present'].get(s) else ('not found' if res['yolo_present'] else 'n/a')}")
    section("3. Measurements")
    bio = res.get("bio") or {}
    if bio.get("head"):
        hd = bio["head"]
        if res.get("pixel_mm"):
            row("Head-ellipse circumference", f"{hd['circ_mm']:.1f} mm  (HC-equivalent; ellipse fitted to predicted head mask)")
            row("Long / short axis", f"{hd['major_mm']:.1f} mm / {hd['minor_mm']:.1f} mm  (short axis is BPD-like, outer-outer)")
            row("Pixel spacing", f"{res['pixel_mm']:.4f} mm/pixel")
        else:
            row("Head-ellipse circumference", f"{hd['circ_px']:.0f} px (no pixel spacing -> no mm)")
        row("Ellipse fit quality", f"IoU {hd['fit_iou']:.3f}; {100 * hd['in_frame']:.0f}% of the ellipse inside the frame")
    for s in ("CSP", "LV"):
        if bio.get(s) and res.get("pixel_mm"):
            row(f"{s} region", f"{bio[s]['length_mm']:.1f} mm x {bio[s]['width_mm']:.1f} mm (min-area rectangle)")
    section("4. Consistency check and plane quality")
    if "consistency" in res:
        row("Consistency", res["consistency"]["status"])
        for m in res["consistency"]["messages"]:
            row("", "- " + m)
    if "quality" in res:
        row("Plane-quality score", f"{res['quality']:.0f} / 100")
        row("Components", ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in res["quality_components"].items()))
    section("5. Text report")
    pdf.multi_cell(0, 5, _safe(vlm_text or res.get("report", "")), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(0, 4, "All outputs describe anatomy annotated in the training dataset (Alzubaidi et al., Data in Brief 2023). "
                         "No clinical interpretation is made. Measurements are automated estimates and must be verified by a qualified sonographer.")
    pdf.output(str(out_path))
    return str(out_path)
