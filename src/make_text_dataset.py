"""Generate a vision-language dataset (template reports + question/answer pairs) from the existing labels.

Every statement is derived from a label in the dataset:
  * plane            - folder the image was released in (Trans-thalamic / -cerebellum / -ventricular)
  * structures       - CVAT shapes (Brain ellipse, CSP rotated box, LV rotated box)
  * location         - centre of each annotated shape, in thirds of the image frame
  * size (mm)        - shape geometry x the dataset's 'Pixel in mm' CSV value (not available for 'Diverse')
Absence is phrased as "not marked in the annotation" (the dataset only proves what was annotated).
No diagnostic language is ever produced; a check below enforces it.

Output: data/fv/text/{train,val,test}.json  (lists of {id, image, task, type, question, answer})
        data/fv/text/reports_{split}.json  (one template report per image)
Splits are copied from annotations.json, i.e. identical to the patient-grouped splits used everywhere else.

  python src/make_text_dataset.py
"""
from __future__ import annotations

import collections
import json
import random
import re

from common import DATA, PLANE_SHORT, load_annotations, save_json

OUT = DATA / "text"
FORBIDDEN = re.compile(r"\b(normal|abnormal\w*|anomal\w*|diagnos\w*|healthy|patholog\w*|malform\w*|disease|"
                       r"lesion|syndrome|risk|ventriculomegaly)\b", re.I)
NAMES = {"Brain": "head (brain) ellipse", "CSP": "cavum septi pellucidi (CSP)", "LV": "lateral ventricle (LV)"}
REPORT_PROMPT = "Write a structured report of the annotated anatomy in this fetal head ultrasound image."


def region(x, y, w=959, h=661):
    col = "left" if x < w / 3 else "right" if x > 2 * w / 3 else "centre"
    row = "upper" if y < h / 3 else "lower" if y > 2 * h / 3 else "middle"
    return f"{row} {col}" if not (row == "middle" and col == "centre") else "centre"


def shape_centre(s):
    if "cx" in s:
        return s["cx"], s["cy"]
    return (s["xtl"] + s["xbr"]) / 2, (s["ytl"] + s["ybr"]) / 2


def head_fraction(e):
    import math
    return math.pi * e["rx"] * e["ry"] / (959 * 661)


def size_bucket(frac):
    return "small" if frac < 0.25 else "large" if frac > 0.45 else "medium"


def facts(r):
    f = {"plane": r["plane"], "structures": [s for s in ("Brain", "CSP", "LV") if r["present"][s]]}
    shapes = {s: [x for x in r["ellipses"] + r["boxes"] if x["label"] == s] for s in ("Brain", "CSP", "LV")}
    f["location"] = {s: region(*shape_centre(max(v, key=lambda x: x.get("rx", 0) * x.get("ry", 0) or
                                                     (x.get("xbr", 0) - x.get("xtl", 0)) * (x.get("ybr", 0) - x.get("ytl", 0)))))
                     for s, v in shapes.items() if v}
    if shapes["Brain"]:
        e = max(shapes["Brain"], key=lambda e: e["rx"] * e["ry"])
        f["head_fraction"] = head_fraction(e)
    f["gt"] = r["gt"]
    f["pixel_mm"] = r["pixel_mm"]
    return f


def join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def report(r, f):
    lines = []
    if f["plane"]:
        lines.append(f"Plane: {f['plane']} (dataset label).")
    else:
        lines.append("Plane: not labelled in the dataset for this image.")
    if f["structures"]:
        lines.append("Annotated structures: " + join(NAMES[s] for s in f["structures"]) + ".")
    else:
        lines.append("Annotated structures: none.")
    missing = [s for s in ("CSP", "LV") if s not in f["structures"]]
    if missing:
        lines.append("Not marked in the annotation: " + join(NAMES[s] for s in missing) + ".")
    loc = [f"{NAMES[s]} in the {f['location'][s]} of the image" for s in f["structures"]]
    if loc:
        lines.append("Location: " + "; ".join(loc) + ".")
    if "head_fraction" in f:
        lines.append(f"The head ellipse covers about {round(100 * f['head_fraction'])}% of the image area.")
    g = f["gt"]
    if f["pixel_mm"] and "head_circ_mm" in g:
        lines.append(f"Head-ellipse measurements: circumference {g['head_circ_mm']:.0f} mm, long axis "
                     f"{g['head_major_mm']:.1f} mm, short axis {g['head_minor_mm']:.1f} mm.")
        for s in ("CSP", "LV"):
            if f"{s}_length_mm" in g:
                lines.append(f"{s} box: {g[f'{s}_length_mm']:.1f} mm x {g[f'{s}_width_mm']:.1f} mm.")
        lines.append(f"Pixel spacing {f['pixel_mm']:.4f} mm/pixel (dataset CSV).")
    else:
        lines.append("Millimetre measurements: not available (no pixel spacing for this image).")
    lines.append("This report lists annotated anatomy only and gives no clinical interpretation.")
    return " ".join(lines)


def qa_pairs(f, rng):
    qa = []
    if f["plane"]:
        qa.append(("plane", rng.choice(["Which standard fetal head plane is shown in this ultrasound image?",
                                        "What is the imaging plane of this fetal head ultrasound?",
                                        "Name the fetal head plane in this image."]), f["plane"]))
    qa.append(("structures", rng.choice(["Which structures are annotated in this image?",
                                         "List the annotated anatomical structures in this image."]),
               join(NAMES[s] for s in f["structures"]) if f["structures"] else "none"))
    for s in ("CSP", "LV"):
        qa.append((f"{s.lower()}_marked", f"Is the {NAMES[s]} marked in this image? Answer yes or no.",
                   "yes" if s in f["structures"] else "no"))
    for s in f["structures"]:
        qa.append(("location", f"Where is the {NAMES[s]} located in the image?", f"{f['location'][s]}"))
    if "head_fraction" in f:
        qa.append(("head_size_in_frame", "Does the fetal head appear small, medium or large in the image frame?",
                   size_bucket(f["head_fraction"])))
    g = f["gt"]
    if f["pixel_mm"] and "head_circ_mm" in g:
        qa.append(("head_circumference", "What is the head-ellipse circumference in millimetres, to the nearest 10 mm?",
                   f"{int(round(g['head_circ_mm'] / 10.0) * 10)} mm"))
    return qa


def main():
    recs = load_annotations()
    rng = random.Random(2026)
    out = collections.defaultdict(list)
    reps = collections.defaultdict(list)
    for r in recs:
        f = facts(r)
        img = f"images/{r['group']}/{r['name'].rsplit('.', 1)[0]}.jpg"
        rep = report(r, f)
        assert not FORBIDDEN.search(rep), rep
        reps[r["split"]].append({"id": r["id"], "image": img, "report": rep})
        out[r["split"]].append({"id": r["id"], "image": img, "task": "report", "type": "report",
                                "question": REPORT_PROMPT, "answer": rep})
        for t, q, a in qa_pairs(f, rng):
            assert not FORBIDDEN.search(q + " " + a)
            out[r["split"]].append({"id": r["id"], "image": img, "task": "qa", "type": t, "question": q, "answer": a})
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}
    for s in ("train", "val", "test"):
        save_json(out[s], OUT / f"{s}.json")
        save_json(reps[s], OUT / f"reports_{s}.json")
        stats[s] = {"images": len(reps[s]), "samples": len(out[s]),
                    "by_type": dict(collections.Counter(x["type"] for x in out[s]))}
    stats["plane_short"] = PLANE_SHORT
    stats["note"] = "All text derived from labels; forbidden diagnostic vocabulary checked with regex: " + FORBIDDEN.pattern
    save_json(stats, OUT / "stats.json")
    print(json.dumps(stats, indent=1))
    print("example report:\n", reps["test"][0]["report"])


if __name__ == "__main__":
    main()
