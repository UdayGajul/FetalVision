"""Copy the held-out test images into one easy-to-browse folder, with a ground-truth spreadsheet, so results can be
checked by hand in the demo.

  python src/export_test_set.py      -> test_set/{Trans-thalamic,Trans-cerebellum,Trans-ventricular,Diverse}/*.png
                                        test_set/ground_truth.csv

ground_truth.csv has, per image: the true plane, which structures are annotated, the annotated head-ellipse
measurements (mm when the dataset gives a pixel size, else px) and, from results/test_predictions.csv, what the
model predicted during evaluation, so you can see which images it gets wrong before you upload them.
"""
import csv
import json
import shutil

from common import ANN_PATH, DATA, RESULTS, ROOT

OUT = ROOT / "test_set"


def main():
    imgs = [r for r in json.load(open(ANN_PATH))["images"] if r["split"] == "test"]
    preds = {}
    p = RESULTS / "test_predictions.csv"
    if p.exists():
        preds = {r["id"]: r for r in csv.DictReader(open(p))}
    rows = []
    for r in sorted(imgs, key=lambda r: (r["group"], r["name"])):
        dst = OUT / r["group"] / r["name"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DATA / "images" / r["id"], dst)
        g, pr = r["gt"], preds.get(r["id"], {})
        mm = r["pixel_mm"] is not None

        def num(x, d=1):
            return "" if x in (None, "", "nan") else f"{float(x):.{d}f}"

        rows.append({
            "file": f"{r['group']}/{r['name']}",
            "true_plane": r["plane"] or "(no plane label - Diverse/HC18)",
            "annotated_CSP": "yes" if r["present"]["CSP"] else "no",
            "annotated_LV": "yes" if r["present"]["LV"] else "no",
            "pixel_mm": num(r["pixel_mm"], 4),
            "true_HC": num(g.get("head_circ_mm") if mm else g.get("head_circ_px")) + (" mm" if mm else " px"),
            "true_long_axis": num(g.get("head_major_mm") if mm else g.get("head_major_px")) + (" mm" if mm else " px"),
            "true_short_axis": num(g.get("head_minor_mm") if mm else g.get("head_minor_px")) + (" mm" if mm else " px"),
            "model_plane": pr.get("pred_plane", ""),
            "model_correct": {"1": "yes", "0": "NO"}.get(pr.get("correct", ""), ""),
            "model_confidence": num(pr.get("conf"), 3),
            "model_flagged_for_review": {"1": "yes", "0": "no", "True": "yes", "False": "no"}.get(pr.get("review_flag", ""), ""),
            "model_HC": num(pr.get("pred_circ_mm") if mm else pr.get("pred_circ_px")),
        })
    with open(OUT / "ground_truth.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = {}
    for r in imgs:
        n[r["group"]] = n.get(r["group"], 0) + 1
    print(f"{len(rows)} test images -> {OUT}  {n}")
    print(f"ground truth -> {OUT / 'ground_truth.csv'}")


if __name__ == "__main__":
    main()
