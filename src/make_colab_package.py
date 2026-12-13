"""Bundle everything the Colab VLM notebook needs into ONE zip: colab_package.zip (project root).

Contents
  fetalvision_vlm/images/<group>/<name>.jpg   448x320 JPEGs (all 3832 annotated images)
  fetalvision_vlm/text/{train,val,test}.json  QA + report samples (from make_text_dataset.py)
  fetalvision_vlm/text/stats.json
  fetalvision_vlm/vlm_utils.py                 collator, generation, metrics
  fetalvision_vlm/MANIFEST.json

  python src/make_colab_package.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile

from PIL import Image

from common import DATA, IMG_DIR, ROOT, load_annotations

PKG = ROOT / "colab_package.zip"


def main():
    recs = load_annotations()
    text = DATA / "text"
    assert (text / "train.json").exists(), "run src/make_text_dataset.py first"
    import sys
    sys.path.insert(0, str(ROOT / "src" / "vlm"))
    from vlm_utils import IMG_SIZE
    tmp = DATA / "colab_build" / "fetalvision_vlm"
    if tmp.parent.exists():
        shutil.rmtree(tmp.parent)
    (tmp / "text").mkdir(parents=True)
    for r in recs:
        out = tmp / "images" / r["group"] / (r["name"].rsplit(".", 1)[0] + ".jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.open(IMG_DIR / r["group"] / r["name"]).convert("L").resize(IMG_SIZE, Image.BICUBIC).save(out, quality=92)
    for f in ("train.json", "val.json", "test.json", "stats.json", "reports_test.json"):
        shutil.copy(text / f, tmp / "text" / f)
    shutil.copy(ROOT / "src" / "vlm" / "vlm_utils.py", tmp / "vlm_utils.py")
    manifest = {"n_images": len(recs), "image_size": IMG_SIZE,
                "splits": {s: len(json.load(open(text / f"{s}.json"))) for s in ("train", "val", "test")},
                "source": "FetalVision make_colab_package.py; splits identical to data/fv/annotations.json"}
    json.dump(manifest, open(tmp / "MANIFEST.json", "w"), indent=2)
    with zipfile.ZipFile(PKG, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(tmp.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(tmp.parent))
    h = hashlib.md5(PKG.read_bytes()).hexdigest()
    print(f"wrote {PKG} ({PKG.stat().st_size / 1e6:.1f} MB) md5={h}")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
