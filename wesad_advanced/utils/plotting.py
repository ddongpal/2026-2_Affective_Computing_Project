"""Shared figure style for the optional ``--plot`` output of each analysis.

matplotlib is imported only when a figure is requested, so the analyses run
without it. Report figures are drawn at their printed width (full text 7.0 in,
one column 3.4 in) and saved as PDF (vector) and PNG (300 dpi).
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

FULL_W, COL_W = 7.0, 3.4

FAMS = ["baseline_lr", "abl_lr_physio", "abl_gbm_base", "advanced"]
FAM_LABEL = {"baseline_lr": "Baseline (stat. + LR)", "abl_lr_physio": "Event feat. + LR (ablation)",
             "abl_gbm_base": "Stat. feat. + HGB (ablation)", "advanced": "Advanced (event + HGB)"}
FAM_SHORT = {"baseline_lr": "Baseline", "abl_lr_physio": "Event + LR", "abl_gbm_base": "Stat. + HGB",
             "advanced": "Advanced"}
FAM_COLOR = {"baseline_lr": "#257de0", "abl_lr_physio": "#f47230", "abl_gbm_base": "#00b894", "advanced": "#f2a600"}
MODES = ["eda", "bvp", "feature_fusion", "prediction_fusion"]
MODE_LABEL = {"eda": "EDA", "bvp": "BVP", "feature_fusion": "FF", "prediction_fusion": "PF"}
MODE_COLOR = {"eda": "#257de0", "bvp": "#f47230", "feature_fusion": "#00b894", "prediction_fusion": "#6a4ce2"}
INK, MUTED, GRID = "#191919", "#555555", "#e3e3e3"

REPORT_RC = {
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.edgecolor": "#888888", "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "pdf.fonttype": 42, "savefig.dpi": 300,
}


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


@contextmanager
def report_style():
    """Report typography for the figures that appear in the final report."""
    plt = pyplot()
    with plt.rc_context(REPORT_RC):
        yield plt


def grid(ax, axis: str = "y") -> None:
    (ax.yaxis if axis == "y" else ax.xaxis).grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, out: Path, name: str, report: bool = True) -> None:
    """Report figures: PDF + PNG, tight bounding box. Others: PNG at 150 dpi."""
    plt = pyplot()
    if report:
        for ext in ("pdf", "png"):
            fig.savefig(Path(out) / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    else:
        fig.savefig(Path(out) / f"{name}.png", dpi=150)
    plt.close(fig)
