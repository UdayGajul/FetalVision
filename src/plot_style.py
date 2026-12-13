"""Consistent, accessible matplotlib styling for all FetalVision figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = "Blues"


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 10,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlecolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES), "lines.linewidth": 2, "lines.markersize": 6,
        "legend.frameon": False, "axes.axisbelow": True,
    })


setup()
