"""Evaluate everything on the held-out TEST split and write results/ + figures.

  python src/evaluate_all.py

Writes
  results/classification_metrics.json   accuracy, macro P/R/F1, confusion matrices (single-task + multi-task)
  results/calibration_uncertainty.json  temperature, ECE before/after, MC-dropout, review flag stats, AUROC
  results/segmentation_metrics.json     Dice/IoU per class (single-task + multi-task)
  results/biometry_metrics.json         head-ellipse circumference / axes MAE in mm, CSP/LV box MAE
  results/consistency_quality.json      consistency-check and quality-score analysis
  results/multitask_comparison.json     single vs multi-task table (acc/F1/Dice/IoU/params/latency)
  results/pipeline_config.json          values the demo needs (temperature, thresholds, priors, sharpness range)
  results/test_predictions.csv          per-image predictions
  results/figures/*.png
"""
from __future__ import annotations

import csv
import json
import math
import time

import cv2
import numpy as np
import torch
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score)

import plot_style  # noqa: F401
import matplotlib.pyplot as plt
from common import (DATA, FIG, IMG_DIR, MODELS, PLANE_SHORT, PLANES, RESULTS, SEG_CLASSES, device, overlay_mask,
                    read_gray, save_json, seed_everything)
from models import build_from_ckpt, count_params
from pipeline import (biometry, consistency_check, gradcam, cam_overlay, quality_score, seg_full_res, sharpness)
from plot_style import SERIES, TEXT2
from train_lib import Data, seg_scores

dev = device()
REVIEW_BUDGET = 0.25


def ece_score(probs, y, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    e, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, c = (pred[m] == y[m]).mean(), conf[m].mean()
            e += m.mean() * abs(acc - c)
            rows.append((float((lo + hi) / 2), float(acc), float(c), int(m.sum())))
    return float(e), rows


def fit_temperature(logits, y):
    t = torch.zeros(1, requires_grad=True)
    L, Y = torch.tensor(logits), torch.tensor(y)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(L / t.exp(), Y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(t.exp())


@torch.no_grad()
def run_model(model, data, idx, mc=0, bs=32):
    out = {"logits": [], "mc": [], "seg_logits_lr": [], "pres": []}
    for i in range(0, len(idx), bs):
        x, *_ = data.batch(idx[i:i + bs], dev)
        o = model(x)
        if "cls" in o:
            out["logits"].append(o["cls"].cpu())
            if mc:
                out["mc"].append(model.mc_cls(x, mc).cpu())
        if "seg" in o:
            out["seg_logits_lr"].append(o["seg"].half().cpu())
        if "pres" in o:
            out["pres"].append(torch.sigmoid(o["pres"]).cpu())
    res = {}
    if out["logits"]:
        res["logits"] = torch.cat(out["logits"]).numpy()
    if out["mc"]:
        res["mc_logits"] = torch.cat(out["mc"], 1).numpy()        # (n, N, C)
    if out["seg_logits_lr"]:
        res["seg_lr"] = torch.cat(out["seg_logits_lr"])
    if out["pres"]:
        res["pres"] = torch.cat(out["pres"]).numpy()
    return res


def latency(model, n=30, bs=1, dev_=dev):
    from common import IN_H, IN_W
    model = model.to(dev_).eval()
    x = torch.rand(bs, 1, IN_H, IN_W, device=dev_)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        if dev_.type == "mps":
            torch.mps.synchronize()
        t = time.time()
        for _ in range(n):
            model(x)
        if dev_.type == "mps":
            torch.mps.synchronize()
    return (time.time() - t) / n * 1000


def cls_metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    pc = precision_recall_fscore_support(y, pred, average=None, labels=[0, 1, 2], zero_division=0)
    return {"accuracy": float((y == pred).mean()), "precision_macro": float(p), "recall_macro": float(r),
            "f1_macro": float(f), "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
            "per_class": {PLANES[i]: {"precision": float(pc[0][i]), "recall": float(pc[1][i]), "f1": float(pc[2][i]),
                                      "support": int(pc[3][i])} for i in range(3)},
            "n": int(len(y))}


def plot_cm(cm, title, path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{100 * norm[i, j]:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if norm[i, j] > 0.6 else "#191919")
    lab = [PLANE_SHORT[p] for p in PLANES]
    ax.set_xticks(range(3), lab)
    ax.set_yticks(range(3), lab)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def main():
    seed_everything()
    FIG.mkdir(parents=True, exist_ok=True)
    data = Data()
    te_all, va_all = data.idx("test"), data.idx("val")
    te_l, va_l = data.idx("test", True), data.idx("val", True)
    y_te, y_va = data.plane[te_l], data.plane[va_l]
    models = {}
    for name in ("plane_cls", "seg_unet", "multitask"):
        p = MODELS / f"{name}.pt"
        if p.exists():
            models[name], _ = build_from_ckpt(p)
            models[name].to(dev)
    summary = {}

    # ============================================================ classification + calibration + uncertainty
    cls_res, calib = {}, {}
    cfg = {}
    for name in ("plane_cls", "multitask"):
        if name not in models:
            continue
        m = models[name]
        rv = run_model(m, data, va_l)
        rt = run_model(m, data, te_l, mc=30)
        pred = rt["logits"].argmax(1)
        cls_res[name] = cls_metrics(y_te, pred)
        plot_cm(cls_res[name]["confusion_matrix"], f"Plane confusion ({'single-task' if name == 'plane_cls' else 'multi-task'}, test)",
                FIG / f"confusion_matrix_{name}.png")
        T = fit_temperature(rv["logits"], y_va)
        sm = lambda z, t=1.0: np.exp(z / t - (z / t).max(-1, keepdims=True)) / np.exp(z / t - (z / t).max(-1, keepdims=True)).sum(-1, keepdims=True)
        p_raw, p_ts = sm(rt["logits"]), sm(rt["logits"], T)
        p_mc = sm(rt["mc_logits"], T).mean(0)
        e_raw, rows_raw = ece_score(p_raw, y_te)
        e_ts, rows_ts = ece_score(p_ts, y_te)
        e_mc, rows_mc = ece_score(p_mc, y_te)
        # uncertainty threshold chosen on VALIDATION with a 25 % expert-review budget:
        # flag the images whose MC-dropout confidence is below the 25th percentile of validation confidences
        rvm = run_model(m, data, va_l, mc=30)
        pv = sm(rvm["mc_logits"], T).mean(0)
        cv, okv = pv.max(1), pv.argmax(1) == y_va
        thr = float(np.quantile(cv, REVIEW_BUDGET))
        val_sel = {"val_flagged_fraction": float((cv < thr).mean()), "val_accuracy_accepted": float(okv[cv >= thr].mean()),
                   "val_accuracy_flagged": float(okv[cv < thr].mean())}
        conf = p_mc.max(1)
        ok = p_mc.argmax(1) == y_te
        ent = -(p_mc * np.log(p_mc + 1e-12)).sum(1)
        flagged = conf < thr
        mi = ent - (-(sm(rt["mc_logits"], T) * np.log(sm(rt["mc_logits"], T) + 1e-12)).sum(-1)).mean(0)
        calib[name] = {
            "temperature": T, "ece_raw": e_raw, "ece_temperature_scaled": e_ts, "ece_mc_dropout_ts": e_mc,
            "nll_raw": float(-np.log(p_raw[np.arange(len(y_te)), y_te] + 1e-12).mean()),
            "nll_ts": float(-np.log(p_ts[np.arange(len(y_te)), y_te] + 1e-12).mean()),
            "accuracy_mc_dropout": float(ok.mean()),
            "review_budget": REVIEW_BUDGET, "review_threshold_conf(25th pct of val confidence)": thr, **val_sel,
            "test_errors_caught_fraction": float(flagged[~ok].mean()) if (~ok).any() else None,
            "test_flagged_fraction": float(flagged.mean()),
            "test_accuracy_accepted": float(ok[~flagged].mean()) if (~flagged).any() else None,
            "test_accuracy_flagged": float(ok[flagged].mean()) if flagged.any() else None,
            "auroc_error_detection_entropy": float(roc_auc_score(~ok, ent)) if (~ok).any() else None,
            "auroc_error_detection_mutual_info": float(roc_auc_score(~ok, mi)) if (~ok).any() else None,
            "reliability_bins_mc": rows_mc,
        }
        if name == "plane_cls":
            cfg["temperature"] = T
            cfg["uncertainty"] = {"conf_threshold": thr, "entropy_threshold": 99.0}
            main_cls = {"p_mc": p_mc, "ok": ok, "conf": conf, "ent": ent, "flagged": flagged}
            # reliability diagram
            fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.8))
            for ax, rows, title, e in ((axs[0], rows_raw, "Before calibration", e_raw), (axs[1], rows_mc, "Temperature-scaled + MC-dropout", e_mc)):
                xs = [r[0] for r in rows]
                ax.bar(xs, [r[1] for r in rows], width=1 / 15 - 0.006, color=SERIES[0], label="Accuracy")
                ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls="--", label="Perfect calibration")
                ax.plot([r[2] for r in rows], [r[1] for r in rows], "o", color=SERIES[1], ms=5, label="Mean confidence")
                ax.set_xlim(0.3, 1)
                ax.set_ylim(0, 1)
                ax.set_xlabel("Confidence")
                ax.set_ylabel("Accuracy")
                ax.set_title(f"{title}\nECE = {e:.3f}")
            axs[0].legend(loc="upper left", fontsize=8)
            fig.savefig(FIG / "reliability_diagram.png")
            plt.close(fig)
            # risk-coverage
            order = np.argsort(-conf)
            cov = np.arange(1, len(order) + 1) / len(order)
            acc_c = np.cumsum(ok[order]) / np.arange(1, len(order) + 1)
            fig, ax = plt.subplots(figsize=(4.8, 3.6))
            ax.plot(cov, acc_c, color=SERIES[0])
            ax.axvline(1 - flagged.mean(), color=SERIES[1], lw=1.2, ls="--")
            ax.text(1 - flagged.mean() - 0.02, acc_c.min() + 0.01, f"review threshold\n{100 * (1 - flagged.mean()):.0f}% auto-accepted",
                    ha="right", fontsize=8, color=TEXT2)
            ax.set_xlabel("Coverage (fraction of images auto-accepted)")
            ax.set_ylabel("Accuracy on accepted images")
            ax.set_title("Selective prediction (MC-dropout confidence)")
            fig.savefig(FIG / "risk_coverage.png")
            plt.close(fig)
    save_json(cls_res, RESULTS / "classification_metrics.json")
    save_json(calib, RESULTS / "calibration_uncertainty.json")
    summary["classification"] = {k: {kk: v[kk] for kk in ("accuracy", "precision_macro", "recall_macro", "f1_macro")} for k, v in cls_res.items()}
    print(json.dumps(summary["classification"], indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "reliability_bins_mc"} for k, v in calib.items()}, indent=1))

    # ============================================================ segmentation (network resolution)
    seg_res, seg_out = {}, {}
    for name in ("seg_unet", "multitask"):
        if name not in models:
            continue
        r = run_model(models[name], data, te_all)
        pred = r["seg_lr"].float().argmax(1).numpy().astype(np.uint8)
        s = seg_scores(pred, data.masks[te_all])
        seg_res[name] = {SEG_CLASSES[c]: v for c, v in s.items()}
        seg_res[name]["mean_fg"] = {"dice": float(np.mean([v["dice"] for v in s.values()])),
                                    "iou": float(np.mean([v["iou"] for v in s.values()]))}
        seg_out[name] = r
        if "pres" in r:
            pp = (r["pres"] > 0.5).astype(int)
            gt = data.present[te_all].astype(int)
            seg_res[name]["presence_head"] = {s_: {"accuracy": float((pp[:, j] == gt[:, j]).mean()),
                                                   "f1": float(f1_score(gt[:, j], pp[:, j], zero_division=0))}
                                              for j, s_ in enumerate(("Brain", "CSP", "LV"))}
    seg_res["note"] = ("Evaluated at the 320x224 network resolution against masks rendered from the CVAT ellipse/boxes. "
                       "Per-image Dice averaged over images where GT or prediction contains the class (an empty "
                       "prediction for a present structure, or a false-positive on an absent one, scores 0).")
    save_json(seg_res, RESULTS / "segmentation_metrics.json")
    print(json.dumps({k: v["mean_fg"] for k, v in seg_res.items() if isinstance(v, dict) and "mean_fg" in v}, indent=1))

    # ============================================================ full-resolution biometry + consistency + quality (single-task models)
    priors = json.load(open(DATA / "split_report.json"))["presence_by_plane_train"]
    cfg["priors"] = priors
    tr_idx = data.idx("train")
    rng = np.random.default_rng(0)
    sh_train = [sharpness(read_gray(IMG_DIR / data.recs[i]["group"] / data.recs[i]["name"])) for i in rng.choice(tr_idx, 400, replace=False)]
    cfg["sharp_p5"], cfg["sharp_p95"] = float(np.percentile(sh_train, 5)), float(np.percentile(sh_train, 95))
    bio_rows, rows_csv = [], []
    segname = "seg_unet" if "seg_unet" in seg_out else "multitask"
    pos_l = {int(i): k for k, i in enumerate(te_l)}
    for k, i in enumerate(te_all):
        rec = data.recs[i]
        lab = seg_full_res(seg_out[segname]["seg_lr"][k:k + 1])
        b = biometry(lab, rec["pixel_mm"])
        row = {"id": rec["id"], "plane": rec["plane"], "pixel_mm": rec["pixel_mm"]}
        g = rec["gt"]
        if b["head"] and "head_circ_px" in g:
            row.update(gt_circ_px=g["head_circ_px"], pred_circ_px=b["head"]["circ_px"],
                       gt_major_px=g["head_major_px"], pred_major_px=b["head"]["major_px"],
                       gt_minor_px=g["head_minor_px"], pred_minor_px=b["head"]["minor_px"])
            if rec["pixel_mm"]:
                row.update(gt_circ_mm=g["head_circ_mm"], pred_circ_mm=b["head"]["circ_mm"],
                           gt_major_mm=g["head_major_mm"], pred_major_mm=b["head"]["major_mm"],
                           gt_minor_mm=g["head_minor_mm"], pred_minor_mm=b["head"]["minor_mm"])
        for s in ("CSP", "LV"):
            if b[s] and f"{s}_length_px" in g and rec["pixel_mm"]:
                row[f"gt_{s}_length_mm"], row[f"pred_{s}_length_mm"] = g[f"{s}_length_mm"], b[s]["length_mm"]
                row[f"gt_{s}_width_mm"], row[f"pred_{s}_width_mm"] = g[f"{s}_width_mm"], b[s]["width_mm"]
        seg_present = {"Brain": b["head"] is not None, "CSP": b["CSP"] is not None, "LV": b["LV"] is not None}
        row.update({f"seg_{s}": int(v) for s, v in seg_present.items()})
        row.update({f"gt_{s}": rec["present"][s] for s in ("Brain", "CSP", "LV")})
        if int(i) in pos_l and "plane_cls" in models:
            j = pos_l[int(i)]
            pm = main_cls["p_mc"][j]
            plane = PLANES[int(pm.argmax())]
            con = consistency_check(plane, {}, seg_present, {}, priors)
            q, comps = quality_score(1 - main_cls["ent"][j] / math.log(3), con["structure_compat"], b["head"],
                                     sharpness(read_gray(IMG_DIR / rec["group"] / rec["name"])), cfg)
            row.update(pred_plane=plane, conf=float(pm.max()), correct=int(main_cls["ok"][j]),
                       review_flag=int(main_cls["flagged"][j]), consistency=con["status"], quality=q,
                       **{f"q_{kk}": vv for kk, vv in comps.items()})
            # per-image Dice of brain for quality correlation
            gt_full = None
        bio_rows.append(row)
    # per-image brain Dice (network res) to relate to quality
    pred_lr = seg_out[segname]["seg_lr"].float().argmax(1).numpy()
    for k, i in enumerate(te_all):
        a, gm = pred_lr[k] > 0, data.masks[i] > 0
        bio_rows[k]["head_dice"] = float(2 * (a & gm).sum() / max(a.sum() + gm.sum(), 1))
    keys = sorted({k for r in bio_rows for k in r})
    with open(RESULTS / "test_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(bio_rows)

    def mae(a, b):
        a, b = np.array(a), np.array(b)
        return {"mae": float(np.abs(a - b).mean()), "median_ae": float(np.median(np.abs(a - b))),
                "mean_signed_error": float((a - b).mean()), "mape_%": float((np.abs(a - b) / b).mean() * 100),
                "pearson_r": float(np.corrcoef(a, b)[0, 1]), "n": int(len(a))}
    bm = {}
    for key, nm in (("circ", "head_ellipse_circumference_mm (HC-equivalent)"), ("major", "head_ellipse_long_axis_mm"),
                    ("minor", "head_ellipse_short_axis_mm (BPD-like, outer-outer)")):
        rr = [r for r in bio_rows if f"pred_{key}_mm" in r]
        bm[nm] = mae([r[f"pred_{key}_mm"] for r in rr], [r[f"gt_{key}_mm"] for r in rr])
        for plane in PLANES:
            rp = [r for r in rr if r["plane"] == plane]
            if rp:
                bm[nm][f"mae_{PLANE_SHORT[plane]}"] = float(np.mean([abs(r[f"pred_{key}_mm"] - r[f"gt_{key}_mm"]) for r in rp]))
    rr = [r for r in bio_rows if "pred_circ_px" in r and r["pixel_mm"] is None]
    if rr:
        bm["head_ellipse_circumference_px (Diverse, no pixel size)"] = mae([r["pred_circ_px"] for r in rr], [r["gt_circ_px"] for r in rr])
    for s in ("CSP", "LV"):
        for d in ("length", "width"):
            rr = [r for r in bio_rows if f"pred_{s}_{d}_mm" in r]
            if rr:
                bm[f"{s}_box_{d}_mm"] = mae([r[f"pred_{s}_{d}_mm"] for r in rr], [r[f"gt_{s}_{d}_mm"] for r in rr])
    n_gt_head = sum(1 for i in te_all if data.recs[i]["ellipses"] and data.recs[i]["pixel_mm"])
    bm["coverage"] = {"test_images_with_gt_ellipse_and_pixel_size": n_gt_head,
                      "with_predicted_ellipse": bm["head_ellipse_circumference_mm (HC-equivalent)"]["n"]}
    bm["definitions"] = ("Ground truth = the annotated brain ellipse (which the dataset paper states includes the skull) "
                         "and rotated CSP/LV boxes, scaled by the CSV 'Pixel in mm'. Prediction = ellipse fitted "
                         "(cv2.fitEllipse) to the predicted head mask and min-area rectangles of predicted CSP/LV "
                         "regions. The circumference is reported as HC-equivalent; the short axis is BPD-like "
                         "(outer-to-outer), not a caliper BPD.")
    save_json(bm, RESULTS / "biometry_metrics.json")
    print(json.dumps({k: (v.get("mae"), v.get("mape_%")) for k, v in bm.items() if isinstance(v, dict) and "mae" in v}, indent=1))
    # biometry plots
    rr = [r for r in bio_rows if "pred_circ_mm" in r]
    if rr:
        a = np.array([r["pred_circ_mm"] for r in rr])
        b = np.array([r["gt_circ_mm"] for r in rr])
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
        for p_, c in zip(PLANES, SERIES):
            sel = np.array([r["plane"] == p_ for r in rr])
            axs[0].scatter(b[sel], a[sel], s=10, color=c, alpha=0.75, label=PLANE_SHORT[p_], edgecolors="none")
            axs[1].scatter((a[sel] + b[sel]) / 2, a[sel] - b[sel], s=10, color=c, alpha=0.75, edgecolors="none")
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
        axs[0].plot([lo, hi], [lo, hi], color=TEXT2, lw=1, ls="--")
        axs[0].set_xlabel("Annotated ellipse circumference (mm)")
        axs[0].set_ylabel("Predicted (mm)")
        axs[0].set_title(f"Head circumference: MAE {np.abs(a - b).mean():.1f} mm")
        axs[0].legend(fontsize=8)
        d = a - b
        for v, ls in ((d.mean(), "-"), (d.mean() + 1.96 * d.std(), "--"), (d.mean() - 1.96 * d.std(), "--")):
            axs[1].axhline(v, color=TEXT2, lw=1, ls=ls)
        axs[1].set_xlabel("Mean of predicted and annotated (mm)")
        axs[1].set_ylabel("Predicted - annotated (mm)")
        axs[1].set_title(f"Bland-Altman: bias {d.mean():.1f} mm, LoA ±{1.96 * d.std():.1f} mm")
        fig.savefig(FIG / "biometry_head_circumference.png")
        plt.close(fig)

    # ============================================================ consistency + quality analysis
    cq = {}
    rr = [r for r in bio_rows if "correct" in r]
    if rr:
        ok = np.array([r["correct"] for r in rr])
        q = np.array([r["quality"] for r in rr])
        cons = np.array([r["consistency"] for r in rr])
        hd = np.array([r["head_dice"] for r in rr])
        cq["consistency_status_counts"] = {s: int((cons == s).sum()) for s in ("consistent", "check", "contradiction")}
        cq["accuracy_by_consistency_status"] = {s: float(ok[cons == s].mean()) for s in ("consistent", "check", "contradiction") if (cons == s).any()}
        cq["quality_auroc_for_detecting_misclassification"] = float(roc_auc_score(1 - ok, -q)) if (ok == 0).any() else None
        cq["quality_mean_correct"] = float(q[ok == 1].mean())
        cq["quality_mean_incorrect"] = float(q[ok == 0].mean()) if (ok == 0).any() else None
        cq["quality_spearman_with_head_dice"] = float(np.corrcoef(np.argsort(np.argsort(q)), np.argsort(np.argsort(hd)))[0, 1])
        bins = [0, 50, 65, 80, 101]
        cq["accuracy_by_quality_band"] = {f"{lo}-{hi - 1}": {"n": int(((q >= lo) & (q < hi)).sum()),
                                                            "accuracy": float(ok[(q >= lo) & (q < hi)].mean()) if ((q >= lo) & (q < hi)).any() else None}
                                         for lo, hi in zip(bins[:-1], bins[1:])}
        flag = np.array([r["review_flag"] for r in rr])
        either = flag.astype(bool) | (cons != "consistent")
        cq["combined_flag(uncertain OR inconsistent)"] = {"flagged_fraction": float(either.mean()),
                                                          "accuracy_unflagged": float(ok[~either].mean()),
                                                          "accuracy_flagged": float(ok[either].mean()) if either.any() else None,
                                                          "errors_caught_fraction": float(either[ok == 0].mean()) if (ok == 0).any() else None}
        save_json(cq, RESULTS / "consistency_quality.json")
        print(json.dumps(cq, indent=1))
        fig, ax = plt.subplots(figsize=(5, 3.6))
        labels = list(cq["accuracy_by_quality_band"].keys())
        vals = [cq["accuracy_by_quality_band"][k]["accuracy"] or 0 for k in labels]
        ns = [cq["accuracy_by_quality_band"][k]["n"] for k in labels]
        ax.bar(labels, vals, color=SERIES[0], width=0.6)
        for i_, (v, n_) in enumerate(zip(vals, ns)):
            ax.text(i_, v + 0.01, f"{100 * v:.0f}%\n(n={n_})", ha="center", fontsize=8, color=TEXT2)
        ax.set_ylim(0, 1.12)
        ax.set_xlabel("Plane-quality score band")
        ax.set_ylabel("Plane classification accuracy")
        ax.set_title("Higher quality score -> more reliable prediction")
        fig.savefig(FIG / "quality_vs_accuracy.png")
        plt.close(fig)

    # ============================================================ single vs multi-task comparison
    comp = {}
    if all(k in models for k in ("plane_cls", "seg_unet", "multitask")):
        cpu = torch.device("cpu")
        for name, ms in (("single-task (classifier + U-Net)", ["plane_cls", "seg_unet"]), ("multi-task (shared encoder)", ["multitask"])):
            params = sum(count_params(models[m]) for m in ms)
            lat_mps = sum(latency(models[m]) for m in ms)
            lat_cpu = sum(latency(models[m], n=10, dev_=cpu) for m in ms)
            for m in ms:
                models[m].to(dev)
            cm_ = cls_res["plane_cls" if "plane_cls" in ms else "multitask"]
            sg = seg_res["seg_unet" if "seg_unet" in ms else "multitask"]
            comp[name] = {"accuracy": cm_["accuracy"], "f1_macro": cm_["f1_macro"],
                          "dice_brain": sg["Brain"]["dice"], "dice_csp": sg["CSP"]["dice"], "dice_lv": sg["Lateral ventricles"]["dice"],
                          "mean_dice": sg["mean_fg"]["dice"], "mean_iou": sg["mean_fg"]["iou"],
                          "params_M": params / 1e6, "latency_ms_mps_bs1": lat_mps, "latency_ms_cpu_bs1": lat_cpu,
                          "ece_ts_mc": calib["plane_cls" if "plane_cls" in ms else "multitask"]["ece_mc_dropout_ts"]}
        save_json(comp, RESULTS / "multitask_comparison.json")
        print(json.dumps(comp, indent=1))
        keys_ = [("accuracy", "Plane\naccuracy"), ("f1_macro", "Plane\nmacro-F1"), ("dice_brain", "Dice Brain"),
                 ("dice_csp", "Dice CSP"), ("dice_lv", "Dice LV"), ("mean_iou", "Mean IoU")]
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [3, 1, 1]})
        names = list(comp)
        xs = np.arange(len(keys_))
        for j, (n_, c) in enumerate(zip(names, SERIES)):
            v = [comp[n_][k] for k, _ in keys_]
            axs[0].bar(xs + (j - 0.5) * 0.38, v, 0.36, color=c, label=n_)
            for x_, vv in zip(xs, v):
                axs[0].text(x_ + (j - 0.5) * 0.38, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=7, color=TEXT2)
        axs[0].set_xticks(xs, [l for _, l in keys_], fontsize=8)
        axs[0].set_ylim(0, 1.22)
        axs[0].legend(fontsize=8, loc="upper center", ncol=2)
        axs[0].set_title("Test-set quality")
        for ax, key, title in ((axs[1], "params_M", "Parameters (M)"), (axs[2], "latency_ms_mps_bs1", "Latency, Mac GPU (ms)")):
            v = [comp[n_][key] for n_ in names]
            ax.bar(["single", "multi"], v, color=SERIES[:2], width=0.6)
            for x_, vv in enumerate(v):
                ax.text(x_, vv * 1.01, f"{vv:.1f}", ha="center", fontsize=8, color=TEXT2)
            ax.set_title(title)
        fig.savefig(FIG / "single_vs_multitask.png")
        plt.close(fig)

    # ============================================================ figures: training curves, overlays, Grad-CAM
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, c in zip(("plane_cls", "seg_unet", "multitask"), SERIES):
        p = MODELS / f"{name}.history.json"
        if not p.exists():
            continue
        h = json.load(open(p))["history"]
        ep = [x["epoch"] for x in h]
        axs[0].plot(ep, [x["train"]["loss"] for x in h], color=c, label=name)
        if "f1" in h[0]["val"]:
            axs[1].plot(ep, [x["val"]["f1"] for x in h], color=c, label=f"{name}: val plane F1")
        if "mean_dice" in h[0]["val"]:
            axs[1].plot(ep, [x["val"]["mean_dice"] for x in h], color=c, ls="--", label=f"{name}: val mean Dice")
    axs[0].set_title("Training loss")
    axs[0].set_xlabel("Epoch")
    axs[1].set_title("Validation metrics")
    axs[1].set_xlabel("Epoch")
    axs[0].legend(fontsize=8)
    axs[1].legend(fontsize=7)
    fig.savefig(FIG / "training_curves.png")
    plt.close(fig)

    # segmentation overlays: GT vs prediction for 6 test images
    rng = np.random.default_rng(3)
    pick = [i for i in rng.choice(te_l, 6, replace=False)]
    fig, axs = plt.subplots(2, 6, figsize=(16, 4.4))
    for j, i in enumerate(pick):
        rec = data.recs[i]
        g = read_gray(IMG_DIR / rec["group"] / rec["name"])
        k = int(np.nonzero(te_all == i)[0][0])
        lab = seg_full_res(seg_out[segname]["seg_lr"][k:k + 1])
        from common import render_mask
        axs[0, j].imshow(overlay_mask(g, render_mask(rec)))
        axs[1, j].imshow(overlay_mask(g, lab))
        axs[0, j].set_title(f"{PLANE_SHORT[rec['plane']]} - annotation", fontsize=9)
        axs[1, j].set_title("prediction", fontsize=9)
        for a in axs[:, j]:
            a.axis("off")
    fig.suptitle("Segmentation on test images (red: brain/head ellipse, green: CSP, blue: LV)", fontsize=10)
    fig.savefig(FIG / "segmentation_examples.png")
    plt.close(fig)

    if "plane_cls" in models:
        m = models["plane_cls"]
        fig, axs = plt.subplots(2, 6, figsize=(16, 4.4))
        picks = []
        for c in range(3):
            cands = [i for i in te_l if data.plane[i] == c]
            picks += list(np.random.default_rng(c).choice(cands, 2, replace=False))
        for j, i in enumerate(picks):
            rec = data.recs[i]
            g = read_gray(IMG_DIR / rec["group"] / rec["name"])
            x = torch.from_numpy(data.images[i]).float().div(255)[None, None].to(dev)
            cam, t = gradcam(m, x)
            axs[0, j].imshow(g, cmap="gray")
            axs[1, j].imshow(cam_overlay(g, cam))
            axs[0, j].set_title(f"true {PLANE_SHORT[rec['plane']]}", fontsize=9)
            axs[1, j].set_title(f"Grad-CAM: pred {PLANE_SHORT[PLANES[t]]}", fontsize=9)
            for a in axs[:, j]:
                a.axis("off")
        fig.suptitle("Where the plane classifier looks (Grad-CAM, last ResNet stage)", fontsize=10)
        fig.savefig(FIG / "gradcam_examples.png")
        plt.close(fig)

    save_json(cfg, RESULTS / "pipeline_config.json")
    summary["segmentation"] = {k: v["mean_fg"] for k, v in seg_res.items() if isinstance(v, dict) and "mean_fg" in v}
    save_json(summary, RESULTS / "summary_core.json")
    print("done")


if __name__ == "__main__":
    main()
