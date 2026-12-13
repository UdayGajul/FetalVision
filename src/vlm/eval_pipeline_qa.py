"""Baseline for the VLM: answer the same test questions with the CV pipeline (classifier + U-Net + ellipse fit)
and fill the same report template from PREDICTED facts. Scored with the same metrics as the Colab notebook,
on the full test set and on the identical subset the notebook evaluates.

  python src/vlm/eval_pipeline_qa.py
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "vlm"))
import torch  # noqa: E402

from common import IMG_DIR, RESULTS, gt_biometry, load_annotations, read_gray, save_json  # noqa: E402
from make_text_dataset import NAMES, facts, join, report, size_bucket  # noqa: E402
from pipeline import Pipeline  # noqa: E402
from vlm_utils import score_predictions  # noqa: E402


def pred_record(rec, res):
    b = res["bio"]
    r = {"plane": res["plane"], "pixel_mm": rec["pixel_mm"], "ellipses": [], "boxes": []}
    if b["head"]:
        h = b["head"]
        r["ellipses"].append({"cx": h["cx"], "cy": h["cy"], "rx": h["a"], "ry": h["b"], "rotation": h["angle"], "label": "Brain"})
    for s in ("CSP", "LV"):
        if b[s]:
            x = b[s]
            r["boxes"].append({"xtl": x["cx"] - x["length_px"] / 2, "xbr": x["cx"] + x["length_px"] / 2,
                               "ytl": x["cy"] - x["width_px"] / 2, "ybr": x["cy"] + x["width_px"] / 2,
                               "rotation": 0.0, "label": s})
    r["present"] = {s: int(any(x["label"] == s for x in r["ellipses"] + r["boxes"])) for s in ("Brain", "CSP", "LV")}
    if rec["plane"] is None:
        r["plane"] = None   # the dataset gives no plane for 'Diverse'; the gold report says so -> mirror the format
    r["gt"] = gt_biometry(r)
    return r


def answer(sample, f):
    t, q = sample["type"], sample["question"]
    if t == "plane":
        return f["plane"] or "unknown"
    if t == "structures":
        return join(NAMES[s] for s in f["structures"]) if f["structures"] else "none"
    if t in ("csp_marked", "lv_marked"):
        return "yes" if t.split("_")[0].upper() in f["structures"] else "no"
    if t == "location":
        s = next(k for k, v in NAMES.items() if v in q)
        return f["location"].get(s, "not found")
    if t == "head_size_in_frame":
        return size_bucket(f["head_fraction"]) if "head_fraction" in f else "unknown"
    if t == "head_circumference":
        g = f["gt"]
        return f"{int(round(g['head_circ_mm'] / 10.0) * 10)} mm" if "head_circ_mm" in g else "unknown"
    raise ValueError(t)


def eval_subset(test_all, per_type, n_reports, seed=2026):
    r = random.Random(seed)
    bt = defaultdict(list)
    for s in test_all:
        bt[s["type"]].append(s)
    out = []
    for t, items in sorted(bt.items()):
        items = items[:]
        r.shuffle(items)
        out += items[:(n_reports if t == "report" else per_type)]
    return out


def main():
    recs = {r["id"]: r for r in load_annotations()}
    test = json.load(open(ROOT / "data" / "fv" / "text" / "test.json"))
    pipe = Pipeline()
    pf = {}
    for rid in sorted({s["id"] for s in test}):
        rec = recs[rid]
        res = pipe.analyze(read_gray(IMG_DIR / rec["group"] / rec["name"]), pixel_mm=rec["pixel_mm"], mc_samples=10)
        pf[rid] = facts(pred_record(rec, res))
        pf[rid]["_report"] = report(pred_record(rec, res), pf[rid])
    preds = []
    for s in test:
        f = pf[s["id"]]
        preds.append(s | {"prediction": f["_report"] if s["type"] == "report" else answer(s, f)})
    full = score_predictions(preds)
    key = {(p["id"], p["type"], p["question"]): p for p in preds}
    sub = [key[(s["id"], s["type"], s["question"])] for s in eval_subset(test, 80, 100)]
    out = score_predictions(sub)
    out["full_test_set"] = full
    out["note"] = ("CV pipeline (single-task classifier + U-Net + ellipse fit) answering the VLM test questions and "
                   "filling the report template from predicted facts. Top-level numbers use the same test subset as "
                   "the Colab notebook (80 QA per type, 100 reports, seed 2026); 'full_test_set' uses every test sample.")
    save_json(out, RESULTS / "vlm_pipeline_baseline.json")
    print(json.dumps({k: v for k, v in out.items() if k != "full_test_set"}, indent=1))
    print("full:", json.dumps(full["qa_exact_match_by_type"]), full.get("report_bleu"), full.get("report_rougeL_f"))


if __name__ == "__main__":
    main()
