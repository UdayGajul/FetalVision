"""Copy a few TEST-split images into app/examples/ for one-click demo runs (file names kept so the demo can
look up their pixel spacing in the dataset CSV).

  python src/make_examples.py
"""
import random
import shutil

from common import IMG_DIR, ROOT, load_annotations

OUT = ROOT / "app" / "examples"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for p in OUT.glob("*.png"):
        p.unlink()
    recs = [r for r in load_annotations() if r["split"] == "test"]
    rng = random.Random(7)
    picks = []
    for g, n in (("Trans-thalamic", 2), ("Trans-cerebellum", 2), ("Trans-ventricular", 2), ("Diverse", 1)):
        cands = [r for r in recs if r["group"] == g and r["ellipses"] and (g == "Diverse" or r["present"]["CSP"])]
        picks += rng.sample(cands, n)
    for r in picks:
        shutil.copy(IMG_DIR / r["group"] / r["name"], OUT / r["name"])
        print(r["group"], r["name"], r["present"])


if __name__ == "__main__":
    main()
