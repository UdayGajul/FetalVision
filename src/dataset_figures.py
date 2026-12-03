"""Dataset overview figure: images per split/group and annotated head-ellipse circumference (mm) per plane.

  python src/dataset_figures.py
"""
import collections

import numpy as np

import plot_style  # noqa: F401
import matplotlib.pyplot as plt
from common import FIG, PLANE_SHORT, PLANES, load_annotations
from plot_style import SERIES, TEXT2


def main():
    recs = load_annotations()
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    groups = PLANES + ["Diverse"]
    splits = ["train", "val", "test"]
    cnt = collections.Counter((r["group"], r["split"]) for r in recs)
    x = np.arange(len(groups))
    bottom = np.zeros(len(groups))
    for s, c in zip(splits, SERIES):
        v = np.array([cnt[(g, s)] for g in groups])
        axs[0].bar(x, v, 0.6, bottom=bottom, color=c, label=s, edgecolor="white", linewidth=1.5)
        bottom += v
    for i, b in enumerate(bottom):
        axs[0].text(i, b + 20, str(int(b)), ha="center", fontsize=8, color=TEXT2)
    axs[0].set_xticks(x, [PLANE_SHORT.get(g, g) for g in groups])
    axs[0].set_title("Images per group and split (patient-grouped)")
    axs[0].legend(fontsize=8)
    pres = {g: [np.mean([r["present"][s] for r in recs if r["group"] == g]) for s in ("Brain", "CSP", "LV")] for g in groups}
    for j, (s, c) in enumerate(zip(("Brain", "CSP", "LV"), SERIES)):
        axs[1].bar(x + (j - 1) * 0.26, [pres[g][j] for g in groups], 0.24, color=c, label=s)
    axs[1].set_xticks(x, [PLANE_SHORT.get(g, g) for g in groups])
    axs[1].set_ylim(0, 1.2)
    axs[1].set_title("Fraction of images with structure annotated")
    axs[1].legend(fontsize=8, loc="upper center", ncol=3)
    for p, c in zip(PLANES, SERIES):
        v = [r["gt"]["head_circ_mm"] for r in recs if r["plane"] == p and "head_circ_mm" in r["gt"]]
        axs[2].hist(v, bins=40, range=(50, 400), histtype="step", color=c, lw=2, label=f"{PLANE_SHORT[p]} (median {np.median(v):.0f} mm)")
    axs[2].set_xlabel("Annotated head-ellipse circumference (mm)")
    axs[2].set_title("Head size from annotations x CSV pixel size")
    axs[2].legend(fontsize=8)
    fig.savefig(FIG / "dataset_overview.png")
    print("saved")


if __name__ == "__main__":
    main()
