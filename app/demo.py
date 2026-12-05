"""FetalVision live demo (Gradio, local only).

  python app/demo.py            -> http://127.0.0.1:7860

One upload shows: plane + calibrated confidence, uncertainty flag, Grad-CAM, YOLO boxes, segmentation overlay,
mm measurements, consistency check, plane-quality score, text report (fine-tuned VLM if models/vlm_adapter/
exists, otherwise template) and a downloadable PDF report.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

import gradio as gr  # noqa: E402

from common import ANN_PATH, PLANES  # noqa: E402
from pipeline import Pipeline  # noqa: E402
from report_pdf import build_pdf  # noqa: E402
from vlm_local import LocalVLM  # noqa: E402

EX_DIR = ROOT / "app" / "examples"
PIPE = Pipeline()
VLM = LocalVLM()
PIXEL_MM, GT = {}, {}
if ANN_PATH.exists():
    for r in json.load(open(ANN_PATH))["images"]:
        GT[r["name"]] = r
        if r["pixel_mm"]:
            PIXEL_MM[r["name"]] = r["pixel_mm"]


def lookup_pixel_mm(path):
    """Pixel spacing from the dataset CSV when the uploaded file is a dataset image (same file name)."""
    if not path:
        return None
    return PIXEL_MM.get(Path(path).name)


def gt_check(path, r, px):
    """If the uploaded file is a dataset image (same file name), compare the outputs with its annotation."""
    g = GT.get(Path(path).name)
    if g is None:
        return ("### Ground truth check\nNot a dataset image (file name not found in the annotations), so there is "
                "nothing to compare with. Use images from the `test_set/` folder to verify results.")
    ok = lambda b: "✅" if b else "❌"  # noqa: E731
    L = [f"### Ground truth check - `{g['group']}/{g['name']}` ({g['split']} split)"]
    if g["split"] != "test":
        L.append(f"**Warning:** this image is in the **{g['split']}** split, so the model saw it (or tuned on it) "
                 "during development. Only test-split images give an honest check.")
    L += ["", "| | annotation (truth) | model | match |", "|---|---|---|---|"]
    if g["plane"]:
        L.append(f"| plane | {g['plane']} | {r.get('plane')} | {ok(g['plane'] == r.get('plane'))} |")
    else:
        L.append(f"| plane | *no plane label (Diverse/HC18 image) - cannot be checked* | {r.get('plane')} | – |")
    seg, yp = r.get("seg_present", {}), r.get("yolo_present", {})
    for s in ("Brain", "CSP", "LV"):
        found = bool(seg.get(s) or yp.get(s))
        if not g["present"][s] and found:
            m = "⚠️ not annotated, but annotations are incomplete (unclear, not proof of an error)"
        else:
            m = ok(bool(g["present"][s]) == found)
        L.append(f"| {s} | {'annotated' if g['present'][s] else 'not annotated'} | {'found' if found else 'not found'} | {m} |")
    h, gt = (r.get("bio") or {}).get("head"), g["gt"]
    if h and gt.get("head_circ_px"):
        if px and gt.get("head_circ_mm"):
            for k, lab in (("circ", "head circumference"), ("major", "long axis"), ("minor", "short axis")):
                t, m = gt[f"head_{k}_mm"], h[f"{k}_mm"]
                L.append(f"| {lab} | {t:.1f} mm | {m:.1f} mm | error {m - t:+.1f} mm ({100 * abs(m - t) / t:.1f}%) |")
        else:
            t, m = gt["head_circ_px"], h["circ_px"]
            L.append(f"| head circumference | {t:.0f} px | {m:.0f} px | error {m - t:+.1f} px ({100 * abs(m - t) / t:.1f}%) |")
    L.append("\nFor reference, on the whole test set: plane accuracy 86.9%, head-circumference mean error 3.6 mm (1.5%).")
    return "\n".join(L)


def fmt_status():
    s = [f"- **{k}**: {v}" for k, v in PIPE.status.items()]
    s.append(f"- **calibration**: temperature T={PIPE.T:.2f}, review threshold "
             f"{PIPE.cfg.get('uncertainty', {}).get('conf_threshold', 0.7):.2f}")
    s.append(f"- **{VLM.status()}**")
    return "\n".join(s)


def analyze(path, manual_mm, yolo_conf, use_mt, use_vlm):
    if not path:
        raise gr.Error("Upload an image or click an example.")
    t0 = time.time()
    img = np.array(Image.open(path).convert("L"))
    px = manual_mm if manual_mm and manual_mm > 0 else lookup_pixel_mm(path)
    src = "manual entry" if manual_mm and manual_mm > 0 else ("dataset CSV" if px else "not available")
    r = PIPE.analyze(img, pixel_mm=px, yolo_conf=yolo_conf, use_multitask=use_mt)
    # ---------- headline
    flag = "LOW CONFIDENCE - needs expert review" if r.get("needs_review") else "Confident"
    cons = r.get("consistency", {})
    icon = {"consistent": "OK", "check": "CHECK", "contradiction": "CONTRADICTION"}.get(cons.get("status"), "")
    q = r.get("quality", 0)
    qlab = "good standard plane" if q >= 75 else ("acceptable - review" if q >= 60 else "poor / non-standard - reacquire")
    head = (f"## {r.get('plane', 'n/a')}  ·  {100 * r.get('confidence', 0):.1f}% calibrated confidence\n"
            f"**Uncertainty:** {flag} (MC-dropout entropy {r.get('entropy', 0):.3f}, mutual information {r.get('mutual_info', 0):.3f})  \n"
            f"**Consistency check:** [{icon}] " + " ".join(cons.get("messages", [])) + "  \n"
            f"**Plane-quality score:** {q:.0f}/100 - {qlab}  \n"
            f"**Pixel spacing:** {f'{px:.4f} mm/px ({src})' if px else 'not available - measurements shown in pixels'}  \n"
            f"*Model: {'multi-task (shared encoder)' if use_mt else 'single-task classifier + U-Net'}; processed in {time.time() - t0:.1f}s*")
    # ---------- measurements
    rows = []
    bio = r.get("bio") or {}
    if bio.get("head"):
        h = bio["head"]
        if px:
            rows += [["Head-ellipse circumference (HC-equivalent)", f"{h['circ_mm']:.1f} mm"],
                     ["Head-ellipse long axis", f"{h['major_mm']:.1f} mm"],
                     ["Head-ellipse short axis (BPD-like, outer-outer)", f"{h['minor_mm']:.1f} mm"]]
        else:
            rows += [["Head-ellipse circumference", f"{h['circ_px']:.0f} px"], ["Long / short axis", f"{h['major_px']:.0f} / {h['minor_px']:.0f} px"]]
        rows += [["Ellipse fit IoU / in frame", f"{h['fit_iou']:.3f} / {100 * h['in_frame']:.0f}%"]]
    for s in ("CSP", "LV"):
        if bio.get(s):
            b = bio[s]
            rows.append([f"{s} region (length x width)", f"{b['length_mm']:.1f} x {b['width_mm']:.1f} mm" if px
                         else f"{b['length_px']:.0f} x {b['width_px']:.0f} px"])
        else:
            rows.append([f"{s} region", "not found"])
    for k, v in (r.get("quality_components") or {}).items():
        rows.append([f"quality: {k.replace('_', ' ')}", f"{v:.2f}"])
    # ---------- text report
    report = r["report"]
    vlm_text = None
    if use_vlm and VLM.available:
        vlm_text = VLM.report(Image.open(path))
        if vlm_text:
            report = "[Fine-tuned VLM report - experimental, unverified; QA accuracy 56% on test]\n" + vlm_text + "\n\n[Pipeline measurements]\n" + r["report"]
    if use_vlm and not VLM.available:
        report = "[Template report - no VLM adapter in models/vlm_adapter/]\n" + report
    # ---------- pdf
    pdf_path = Path(tempfile.gettempdir()) / f"FetalVision_report_{Path(path).stem}.pdf"
    build_pdf(r, Path(path).name, pdf_path, vlm_text=report)
    det = {k: v for k, v in r.items() if k in ("plane", "probs", "confidence", "entropy", "mutual_info", "needs_review",
                                                "seg_present", "yolo_present", "boxes", "consistency", "quality",
                                                "quality_components", "seg_pixels", "pixel_mm")}
    return (head, r.get("probs", {}), r.get("gradcam"), r.get("yolo_image"), r.get("seg_overlay"), rows, report,
            str(pdf_path), json.loads(json.dumps(det, default=float)), gt_check(path, r, px))


def build():
    examples = sorted(str(p) for p in EX_DIR.glob("*.png"))
    with gr.Blocks(title="FetalVision") as demo:
        gr.Markdown("# FetalVision - fetal head ultrasound analysis\n"
                    "Plane classification · uncertainty · Grad-CAM · structure detection · segmentation · "
                    "biometry · consistency check · plane quality · report. *Research prototype - not for clinical use.*")
        with gr.Accordion("Model status", open=False):
            gr.Markdown(fmt_status())
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="filepath", label="Ultrasound image", height=300)
                mm = gr.Number(value=0, label="Pixel spacing mm/px (0 = take from dataset CSV if this is a dataset image)")
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="YOLO confidence threshold")
                use_mt = gr.Checkbox(value=False, label="Use the multi-task model (one shared encoder)")
                use_vlm = gr.Checkbox(value=False, label="Text report from fine-tuned VLM (experimental, less accurate than template; needs models/vlm_adapter/)")
                btn = gr.Button("Analyze", variant="primary")
                gr.Examples(examples=examples, inputs=inp, label="Test-set examples (never seen in training)")
            with gr.Column(scale=2):
                head = gr.Markdown()
                probs = gr.Label(label="Plane probabilities (calibrated, MC-dropout mean)", num_top_classes=3)
                gtbox = gr.Markdown()
        with gr.Row():
            cam = gr.Image(label="Grad-CAM (what the classifier looks at)")
            det = gr.Image(label="YOLO detections")
            seg = gr.Image(label="Segmentation (red brain/head, green CSP, blue LV)")
        with gr.Row():
            meas = gr.Dataframe(headers=["Measurement", "Value"], label="Measurements & quality components")
            rep = gr.Textbox(label="Text report", lines=10)
        with gr.Row():
            pdf = gr.File(label="PDF report")
            js = gr.JSON(label="Raw outputs")
        outs = [head, probs, cam, det, seg, meas, rep, pdf, js, gtbox]
        btn.click(analyze, [inp, mm, conf, use_mt, use_vlm], outs)
        inp.change(lambda p, a, b, c, d: analyze(p, a, b, c, d) if p else [gr.update()] * len(outs),
                   [inp, mm, conf, use_mt, use_vlm], outs)
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)), show_error=True,
                   theme=gr.themes.Soft())
