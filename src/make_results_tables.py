"""Render every metrics table from results/*.json as Markdown (results/tables.md), so RESULTS.md numbers are
copied from the measured outputs, never typed by hand.

  python src/make_results_tables.py
"""
import json

from common import DATA, PLANES, RESULTS

L = []


def load(name):
    p = RESULTS / name
    return json.load(open(p)) if p.exists() else None


def f(x, d=3):
    return "–" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def pct(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}%"


def table(header, rows):
    L.append("| " + " | ".join(header) + " |")
    L.append("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        L.append("| " + " | ".join(str(c) for c in r) + " |")
    L.append("")


def main():
    sr = json.load(open(DATA / "split_report.json"))
    L.append("### Split\n")
    table(["split", "TT", "TC", "TV", "Diverse", "total"],
          [[s] + [sr["counts"].get(f"{s}/{g}", 0) for g in PLANES + ["Diverse"]] + [sr["split_sizes"][s]] for s in ("train", "val", "test")])
    L.append(f"Patients: {sr['n_patients']}; patients in more than one split: {len(sr['patients_in_multiple_splits'])}; "
             f"near-duplicate pairs across patients (merged into one group): {sr['n_near_duplicate_pairs_across_patients']}; "
             f"near-duplicate pairs crossing splits: {sr['near_duplicate_pairs_crossing_splits_after_grouping']}.\n")

    c = load("classification_metrics.json")
    if c:
        L.append("### Plane classification (test)\n")
        table(["model", "accuracy", "macro precision", "macro recall", "macro F1", "n"],
              [[k, pct(v["accuracy"]), f(v["precision_macro"]), f(v["recall_macro"]), f(v["f1_macro"]), v["n"]] for k, v in c.items()])
        for k, v in c.items():
            L.append(f"Per-class ({k}):\n")
            table(["class", "precision", "recall", "F1", "support"],
                  [[p, f(x["precision"]), f(x["recall"]), f(x["f1"]), x["support"]] for p, x in v["per_class"].items()])
            cm = v["confusion_matrix"]
            table(["true \\ pred"] + ["TT", "TC", "TV"], [[n] + cm[i] for i, n in enumerate(["TT", "TC", "TV"])])
    u = load("calibration_uncertainty.json")
    if u:
        L.append("### Calibration and uncertainty (test)\n")
        table(["model", "T", "ECE raw", "ECE temp-scaled", "ECE TS+MC-dropout", "NLL raw", "NLL TS", "AUROC error (entropy)", "AUROC error (MI)"],
              [[k, f(v["temperature"], 2), f(v["ece_raw"]), f(v["ece_temperature_scaled"]), f(v["ece_mc_dropout_ts"]), f(v["nll_raw"]),
                f(v["nll_ts"]), f(v["auroc_error_detection_entropy"]), f(v["auroc_error_detection_mutual_info"])] for k, v in u.items()])
        table(["model", "review threshold", "flagged (test)", "acc. accepted", "acc. flagged", "errors caught"],
              [[k, f(v["review_threshold_conf(25th pct of val confidence)"], 3), pct(v["test_flagged_fraction"]),
                pct(v["test_accuracy_accepted"]), pct(v["test_accuracy_flagged"]), pct(v.get("test_errors_caught_fraction"))] for k, v in u.items()])
    s = load("segmentation_metrics.json")
    if s:
        L.append("### Segmentation (test, per-image Dice / IoU)\n")
        rows = []
        for k, v in s.items():
            if not isinstance(v, dict) or "mean_fg" not in v:
                continue
            rows.append([k] + [f"{f(v[c]['dice'])} / {f(v[c]['iou'])}" for c in ("Brain", "CSP", "Lateral ventricles")] +
                        [f"{f(v['mean_fg']['dice'])} / {f(v['mean_fg']['iou'])}"] +
                        [f"{f(v[c]['dice_global'])}" for c in ("Brain", "CSP", "Lateral ventricles")])
        table(["model", "Brain", "CSP", "LV", "mean", "global Dice Brain", "global Dice CSP", "global Dice LV"], rows)
        if "multitask" in s and "presence_head" in s["multitask"]:
            table(["structure", "presence accuracy (multi-task head)", "presence F1"],
                  [[k, pct(v["accuracy"]), f(v["f1"])] for k, v in s["multitask"]["presence_head"].items()])
    y = load("yolo_metrics.json")
    if y:
        L.append("### YOLO detection\n")
        rows = []
        for sp in ("val", "test"):
            v = y[sp]
            rows.append([sp, "all", f(v["precision"]), f(v["recall"]), f(v["map50"]), f(v["map50_95"])])
            for cl, x in v["per_class"].items():
                rows.append([sp, cl, f(x["precision"]), f(x["recall"]), f(x["map50"]), f(x["map50_95"])])
        table(["split", "class", "precision", "recall", "mAP@0.5", "mAP@0.5:0.95"], rows)
    b = load("biometry_metrics.json")
    if b:
        L.append("### Biometry (test)\n")
        rows = []
        for k, v in b.items():
            if isinstance(v, dict) and "mae" in v:
                rows.append([k, f(v["mae"], 2), f(v["median_ae"], 2), f(v["mean_signed_error"], 2), f(v["mape_%"], 1) + "%",
                             f(v["pearson_r"], 3), v["n"]] + [f(v.get(f"mae_{p}"), 2) for p in ("TT", "TC", "TV")])
        table(["measurement", "MAE", "median AE", "bias", "MAPE", "Pearson r", "n", "MAE TT", "MAE TC", "MAE TV"], rows)
    cq = load("consistency_quality.json")
    if cq:
        L.append("### Consistency check and quality score (test, labelled planes)\n")
        table(["consistency status", "n", "plane accuracy"],
              [[k, cq["consistency_status_counts"][k], pct(cq["accuracy_by_consistency_status"].get(k))] for k in cq["consistency_status_counts"]])
        table(["quality band", "n", "plane accuracy"], [[k, v["n"], pct(v["accuracy"])] for k, v in cq["accuracy_by_quality_band"].items()])
        L.append(f"Quality score AUROC for detecting a misclassification: {f(cq['quality_auroc_for_detecting_misclassification'])}; "
                 f"mean quality correct {f(cq['quality_mean_correct'], 1)} vs incorrect {f(cq['quality_mean_incorrect'], 1)}; "
                 f"Spearman with head Dice {f(cq['quality_spearman_with_head_dice'])}.\n")
        cf = cq["combined_flag(uncertain OR inconsistent)"]
        L.append(f"Combined flag (uncertain OR not consistent): flags {pct(cf['flagged_fraction'])}, accuracy unflagged "
                 f"{pct(cf['accuracy_unflagged'])}, flagged {pct(cf['accuracy_flagged'])}, catches {pct(cf['errors_caught_fraction'])} of errors.\n")
    m = load("multitask_comparison.json")
    if m:
        L.append("### Single-task vs multi-task (test)\n")
        table(["setup", "plane acc", "macro F1", "Dice Brain", "Dice CSP", "Dice LV", "mean Dice", "mean IoU", "params (M)",
               "latency MPS bs1 (ms)", "latency CPU bs1 (ms)", "ECE"],
              [[k, pct(v["accuracy"]), f(v["f1_macro"]), f(v["dice_brain"]), f(v["dice_csp"]), f(v["dice_lv"]), f(v["mean_dice"]),
                f(v["mean_iou"]), f(v["params_M"], 2), f(v["latency_ms_mps_bs1"], 1), f(v["latency_ms_cpu_bs1"], 1), f(v["ece_ts_mc"])]
               for k, v in m.items()])
    le = load("label_efficiency.json")
    if le:
        L.append("### Label efficiency (test plane accuracy / macro-F1)\n")
        fr = ["0.1", "0.25", "0.5", "1.0"]
        rows = []
        for init, v in le["results"].items():
            rows.append([init] + [f"{pct(v[x]['accuracy'])} / {f(v[x]['f1_macro'])}" if x in v else "–" for x in fr])
        n = next(iter(le["results"].values()))
        table(["initialisation"] + [f"{int(float(x) * 100)}% ({n[x]['n_labelled_train']} imgs)" if x in n else x for x in fr], rows)
        if le.get("ssl_knn_probe"):
            h = [x for x in le["ssl_knn_probe"] if "knn_val_acc" in x]
            L.append("SimCLR kNN probe (val plane accuracy, frozen features): " + ", ".join(f"ep {x['epoch']}: {pct(x['knn_val_acc'])}" for x in h) + "\n")
    r = load("robustness.json")
    if r:
        L.append("### Robustness (test)\n")
        rows = []
        for kind, lv in r["results"].items():
            for row in lv:
                rows.append([kind, row["level"]] + [pct(row.get(mm, {}).get("accuracy")) for mm in ("plane_cls", "multitask")] +
                            [f(row.get(mm, {}).get("mean_dice")) for mm in ("seg_unet", "multitask")])
        table(["corruption", "level", "acc single", "acc multi", "Dice single", "Dice multi"], rows)
    e = load("efficiency.json")
    if e:
        L.append("### Efficiency (Apple M5, batch 1)\n")
        table(["model", "params (M)", "size (MB)", "PyTorch CPU", "PyTorch MPS fp32", "PyTorch MPS fp16", "MPS bs32 img/s",
               "Core ML all (ANE)", "Core ML GPU", "Core ML CPU", "Core ML vs torch argmax agree", "ONNX"],
              [[k, f(v["params_M"], 2), f(v["checkpoint_MB"], 1), f(v["latency_ms_cpu_fp32_bs1"], 1), f(v.get("latency_ms_mps_fp32_bs1"), 1),
                f(v.get("latency_ms_mps_fp16_bs1"), 1), f(v.get("throughput_img_s_mps_fp32_bs32"), 0),
                f(v["coreml"].get("latency_ms_coreml_all_bs1"), 2), f(v["coreml"].get("latency_ms_coreml_gpu_bs1"), 1),
                f(v["coreml"].get("latency_ms_coreml_cpu_bs1"), 1), pct(v["coreml"].get("argmax_agreement_vs_torch"), 2),
                v["onnx"].get("checker", "fail")] for k, v in e.items()])
    vb = load("vlm_pipeline_baseline.json")
    vm = load("vlm_metrics.json")
    if vb or vm:
        L.append("### Vision-language (test subset: 80 QA per type, 100 reports)\n")
        cols = {}
        if vm:
            for k in ("zero_shot_base", "fine_tuned"):
                if k in vm:
                    cols[k] = vm[k]
        if vb:
            cols["cv_pipeline_template"] = vb
        types = sorted(next(iter(cols.values()))["qa_exact_match_by_type"])
        rows = [[t] + [pct(v["qa_exact_match_by_type"].get(t)) for v in cols.values()] for t in types]
        rows.append(["**QA overall**"] + [pct(v["qa_exact_match_overall"]) for v in cols.values()])
        rows.append(["report BLEU"] + [f(v.get("report_bleu"), 1) for v in cols.values()])
        rows.append(["report ROUGE-1 F"] + [f(v.get("report_rouge1_f")) for v in cols.values()])
        rows.append(["report ROUGE-L F"] + [f(v.get("report_rougeL_f")) for v in cols.values()])
        table(["metric"] + list(cols), rows)
    (RESULTS / "tables.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
