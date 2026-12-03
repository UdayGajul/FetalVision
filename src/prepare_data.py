"""Build the FetalVision working dataset directly from the original Zenodo ZIPs (read-only).

Outputs (data/fv/):
  images/<group>/<name>.png      grayscale copies of the 959x661 dataset images
  images/extra/<group>/<name>    original-size images with no resized/annotated counterpart (unlabelled, SSL only)
  masks/<group>/<name>.png       indexed masks rendered from the CVAT ellipse / rotated boxes
  annotations.json               per-image record: plane, patient, split, pixel size, exact shapes
  cache_384x256.npz              network-resolution image/mask arrays
  yolo/                          Ultralytics dataset (Brain, CSP, LV axis-aligned boxes)
  split_report.json              split counts + leakage checks
  mask_validation.json           agreement of rendered masks with the dataset's own segmentation export

Split policy: grouped by patient (FETAL_PLANES_DB 'PatientXXXXX' prefix, HC18 subject number),
so every image of a patient - all planes, the original-size copy and the resized copy - lands
in the same split. Perceptual-hash near-duplicates across patients are merged into one group too.
"""
from __future__ import annotations

import argparse
import collections
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from common import (ANN_PATH, CACHE_PATH, DATA, IMG_DIR, IMG_H, IMG_W, IN_H, IN_W, MASK_DIR, RAW, SEED,
                    render_mask, save_json, gt_biometry)

GROUPS = {
    # group: (resized zip, image folder inside zip, original-size zip, plane label)
    "Trans-thalamic": ("Trans-thalamic.zip", "Trans-thalamic/Trans-thalamic/", "Trans-thalamic-orginal-size.zip", "Trans-thalamic"),
    "Trans-cerebellum": ("Trans-cerebellum.zip", "Trans-cerebellum/Trans-cerebellum/", "Trans-cerebellum-orginal-size.zip", "Trans-cerebellum"),
    "Trans-ventricular": ("Trans-ventricular.zip", "Trans-ventricular/Trans-ventricular/", "Trans-ventricular-orginal-size.zip", "Trans-ventricular"),
    "Diverse": ("Diverse Fetal Head Images.zip", "Diverse Fetal Head Images/Orginal_train_images_to_959_661/",
                "Diverse Fetal Head Images-orginal-image.zip", None),
}


def decode_gray(data: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2GRAY)
    if arr.dtype != np.uint8:
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return arr


def parse_cvat(xml_text: str) -> dict:
    root = ET.fromstring(xml_text)
    out = {}
    for im in root.iter("image"):
        ell, boxes = [], []
        for e in im.findall("ellipse"):
            ell.append({k: float(e.get(k)) for k in ("cx", "cy", "rx", "ry")} | {"rotation": float(e.get("rotation", 0)),
                                                                               "label": e.get("label")})
        for b in im.findall("box"):
            boxes.append({k: float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")} | {"rotation": float(b.get("rotation", 0)),
                                                                                    "label": b.get("label")})
        others = [c.tag for c in im if c.tag not in ("ellipse", "box")]
        out[im.get("name")] = {"ellipses": ell, "boxes": boxes, "w": int(im.get("width")), "h": int(im.get("height")),
                               "other_shapes": others}
    return out


def read_pixel_csv(z: zipfile.ZipFile) -> dict:
    names = [n for n in z.namelist() if n.lower().endswith(".csv")]
    out = {}
    for n in names:
        lines = z.read(n).decode("utf-8-sig").splitlines()
        for line in lines[1:]:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0]:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    return out


def patient_of(name: str, group: str) -> str:
    m = re.match(r"(Patient\d+)_", name)
    if m:
        return m.group(1)
    m = re.match(r"(\d+)_\d*HC", name)
    if m:
        return f"HC18_{int(m.group(1)):03d}"
    raise ValueError(name)


def dhash(gray: np.ndarray, size: int = 16) -> int:
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-images", action="store_true", help="reuse already-written images")
    args = ap.parse_args()
    for d in (IMG_DIR, MASK_DIR):
        d.mkdir(parents=True, exist_ok=True)

    records, extras, official_masks = [], [], {}
    for group, (zname, folder, oname, plane) in GROUPS.items():
        z = zipfile.ZipFile(RAW / zname)
        cvat_zip = [n for n in z.namelist() if "CVAT" in n and n.endswith(".zip")][0]
        ann = parse_cvat(zipfile.ZipFile(io.BytesIO(z.read(cvat_zip))).read("annotations.xml").decode())
        pix = read_pixel_csv(z)
        seg_zip = [n for n in z.namelist() if "egment" in n and n.endswith(".zip")][0]
        sz = zipfile.ZipFile(io.BytesIO(z.read(seg_zip)))
        imgs = sorted(n for n in z.namelist() if n.startswith(folder) and n.lower().endswith(".png"))
        (IMG_DIR / group).mkdir(exist_ok=True)
        (MASK_DIR / group).mkdir(exist_ok=True)
        oz = zipfile.ZipFile(RAW / oname)
        orig = {n.split("/")[-1]: n for n in oz.namelist() if n.lower().endswith(".png")}
        print(f"{group}: {len(imgs)} images, {len(ann)} CVAT entries, {len(pix)} pixel sizes, {len(orig)} original-size")
        for n in imgs:
            name = n.split("/")[-1]
            out = IMG_DIR / group / name
            if not (args.skip_images and out.exists()):
                g = decode_gray(z.read(n))
                assert g.shape == (IMG_H, IMG_W), (n, g.shape)
                cv2.imwrite(str(out), g)
            a = ann.get(name, {"ellipses": [], "boxes": [], "other_shapes": []})
            ob = None
            if name in orig:
                with oz.open(orig[name]) as f:
                    head = f.read(24)
                ob = [int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")]
            rec = {
                "id": f"{group}/{name}", "group": group, "name": name, "plane": plane,
                "patient": patient_of(name, group), "pixel_mm": pix.get(name),
                "ellipses": a["ellipses"], "boxes": a["boxes"], "annotated": name in ann,
                "original_size": ob,
            }
            rec["present"] = {s: int(any(x["label"] == s for x in a["ellipses"] + a["boxes"])) for s in ("Brain", "CSP", "LV")}
            records.append(rec)
            stem = Path(name).stem
            if f"SegmentationClass/{stem}.png" in sz.namelist():
                official_masks[rec["id"]] = (sz, f"SegmentationClass/{stem}.png")
        # original-size images that have no resized/annotated counterpart -> unlabelled extras
        names_resized = {n.split("/")[-1] for n in imgs}
        (IMG_DIR / "extra" / group).mkdir(parents=True, exist_ok=True)
        for name, member in orig.items():
            if name not in names_resized:
                g = decode_gray(oz.read(member))
                g = cv2.resize(g, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(IMG_DIR / "extra" / group / name), g)
                extras.append({"id": f"extra/{group}/{name}", "group": group, "patient": patient_of(name, group)})

    # ------------------------------------------------ masks + validation against the dataset's own masks
    ious = collections.defaultdict(list)
    rng = np.random.default_rng(SEED)
    check_ids = set(rng.choice(sorted(official_masks), size=min(400, len(official_masks)), replace=False))
    for rec in records:
        m = render_mask(rec)
        cv2.imwrite(str(MASK_DIR / rec["group"] / rec["name"]), m)
        if rec["id"] in check_ids:
            zf, member = official_masks[rec["id"]]
            col = cv2.imdecode(np.frombuffer(zf.read(member), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
            if col.shape[:2] != m.shape:
                continue
            off = np.zeros(m.shape, np.uint8)
            lm = {}
            for line in zf.read("labelmap.txt").decode().splitlines():
                if line and not line.startswith("#"):
                    nm_, rgb = line.split(":")[:2]
                    lm[nm_] = [int(v) for v in rgb.split(",")]
            for c, nm in ((1, "Brain"), (2, "CSP"), (3, "LV")):
                off[np.all(col == lm[nm], axis=-1)] = c
            for c, nm in ((1, "Brain"), (2, "CSP"), (3, "LV")):
                a, b = m == c, off == c
                if a.sum() + b.sum() > 0:
                    ious[nm].append((a & b).sum() / max((a | b).sum(), 1))
    save_json({"n_checked": len(check_ids),
               "mean_iou_rendered_vs_official": {k: float(np.mean(v)) for k, v in ious.items()},
               "median_iou_rendered_vs_official": {k: float(np.median(v)) for k, v in ious.items()},
               "note": "Official masks may draw shapes in a different z-order; IoU measures how faithfully the "
                       "CVAT shapes were reproduced."}, DATA / "mask_validation.json")
    print("mask validation:", {k: round(float(np.mean(v)), 4) for k, v in ious.items()})

    # ------------------------------------------------ near-duplicate detection (across patients)
    hashes = []
    for rec in records:
        g = cv2.imread(str(IMG_DIR / rec["group"] / rec["name"]), cv2.IMREAD_GRAYSCALE)
        hashes.append(dhash(g))
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for rec in records:
        find(rec["patient"])
    H = np.array([[(h >> i) & 1 for i in range(256)] for h in hashes], dtype=np.uint8)
    dup_pairs = []
    for i in range(len(records)):
        d = np.count_nonzero(H[i + 1:] != H[i], axis=1)
        for j in np.nonzero(d <= 6)[0] + i + 1:
            pi, pj = records[i]["patient"], records[j]["patient"]
            if pi != pj:
                dup_pairs.append((records[i]["id"], records[j]["id"], int(d[j - i - 1])))
                parent[find(pi)] = find(pj)
    groups = [find(r["patient"]) for r in records]

    # ------------------------------------------------ stratified, patient-grouped split (~70/15/15)
    strat = [r["plane"] or "Diverse" for r in records]
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = np.zeros(len(records), int)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(records)), strat, groups)):
        folds[te] = k
    for r, f in zip(records, folds):
        r["split"] = "test" if f == 0 else "val" if f == 1 else "train"
    split_of_group = {}
    for r, g in zip(records, groups):
        assert split_of_group.setdefault(g, r["split"]) == r["split"]
    pat_split = {r["patient"]: r["split"] for r in records}
    for e in extras:
        e["split"] = pat_split.get(e["patient"], "train")

    # sanity: no patient in two splits; no exact pixel duplicates across splits
    leak = collections.defaultdict(set)
    for r in records:
        leak[r["patient"]].add(r["split"])
    multi = [p for p, s in leak.items() if len(s) > 1]
    split_of_id = {r["id"]: r["split"] for r in records}
    cross_dups = [p for p in dup_pairs if split_of_id[p[0]] != split_of_id[p[1]]]
    counts = collections.Counter((r["split"], r["plane"] or "Diverse") for r in records)
    report = {
        "n_images": len(records), "n_extra_unlabelled": len(extras),
        "n_patients": len(leak), "patients_in_multiple_splits": multi,
        "near_duplicate_pairs_across_patients(dhash<=6/256)": dup_pairs[:200],
        "n_near_duplicate_pairs_across_patients": len(dup_pairs),
        "near_duplicate_pairs_crossing_splits_after_grouping": len(cross_dups),
        "counts": {f"{s}/{p}": c for (s, p), c in sorted(counts.items())},
        "split_sizes": dict(collections.Counter(r["split"] for r in records)),
        "pixel_size_available": sum(r["pixel_mm"] is not None for r in records),
        "images_without_brain_ellipse": [r["id"] for r in records if not r["ellipses"]],
        "presence_by_plane_train": {},
    }
    for p in ["Trans-thalamic", "Trans-cerebellum", "Trans-ventricular", None]:
        rs = [r for r in records if r["plane"] == p and r["split"] == "train"]
        report["presence_by_plane_train"][p or "Diverse"] = {s: sum(r["present"][s] for r in rs) / len(rs) for s in ("Brain", "CSP", "LV")}
    save_json(report, DATA / "split_report.json")
    print({k: v for k, v in report.items() if k not in ("near_duplicate_pairs_across_patients(dhash<=6/256)", "images_without_brain_ellipse")})

    for r in records:
        r["gt"] = gt_biometry(r)
    save_json({"images": records, "extras": extras,
               "fields": {"pixel_mm": "mm per pixel of the 959x661 image, from the dataset CSV (None for Diverse)",
                          "gt": "measurements derived from the annotated ellipse/boxes"}}, ANN_PATH)

    # ------------------------------------------------ network-resolution cache
    X = np.zeros((len(records), IN_H, IN_W), np.uint8)
    Y = np.zeros((len(records), IN_H, IN_W), np.uint8)
    for i, r in enumerate(records):
        g = cv2.imread(str(IMG_DIR / r["group"] / r["name"]), cv2.IMREAD_GRAYSCALE)
        X[i] = cv2.resize(g, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        Y[i] = render_mask(r, IN_W, IN_H)
    E = np.zeros((len(extras), IN_H, IN_W), np.uint8)
    for i, e in enumerate(extras):
        g = cv2.imread(str(IMG_DIR / e["id"]), cv2.IMREAD_GRAYSCALE)
        E[i] = cv2.resize(g, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    np.savez_compressed(CACHE_PATH, images=X, masks=Y, extras=E,
                        ids=np.array([r["id"] for r in records]), extra_ids=np.array([e["id"] for e in extras]))
    print("cache", X.shape, E.shape)

    # ------------------------------------------------ YOLO dataset (axis-aligned boxes of the shapes)
    from common import ellipse_points, rotated_box_corners
    ydir = DATA / "yolo"
    for s in ("train", "val", "test"):
        (ydir / "images" / s).mkdir(parents=True, exist_ok=True)
        (ydir / "labels" / s).mkdir(parents=True, exist_ok=True)
    cls_id = {"Brain": 0, "CSP": 1, "LV": 2}
    for r in records:
        stem = f"{r['group'].replace(' ', '_')}__{Path(r['name']).stem}"
        link = ydir / "images" / r["split"] / f"{stem}.png"
        if not link.exists():
            link.symlink_to(IMG_DIR / r["group"] / r["name"])
        lines = []
        for e in r["ellipses"]:
            pts = ellipse_points(e["cx"], e["cy"], e["rx"], e["ry"], e["rotation"])
            lines.append((cls_id["Brain"], pts))
        for b in r["boxes"]:
            lines.append((cls_id[b["label"]], rotated_box_corners(b["xtl"], b["ytl"], b["xbr"], b["ybr"], b["rotation"])))
        with open(ydir / "labels" / r["split"] / f"{stem}.txt", "w") as f:
            for c, pts in lines:
                x0, y0 = np.clip(pts.min(0), 0, [IMG_W, IMG_H])
                x1, y1 = np.clip(pts.max(0), 0, [IMG_W, IMG_H])
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                f.write(f"{c} {(x0 + x1) / 2 / IMG_W:.6f} {(y0 + y1) / 2 / IMG_H:.6f} {(x1 - x0) / IMG_W:.6f} {(y1 - y0) / IMG_H:.6f}\n")
    with open(ydir / "dataset.yaml", "w") as f:
        f.write(f"path: {ydir}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: Brain\n  1: CSP\n  2: LV\n")
    print("done")


if __name__ == "__main__":
    main()
