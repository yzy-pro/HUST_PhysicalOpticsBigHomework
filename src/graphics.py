"""Shared publication settings. Only figure exports are tracked, not raw data."""

import tomllib
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((ROOT / "configs/wang2015.toml").read_text(encoding="utf8"))
FIGURES = ROOT / "report" / "figures"
RESULTS = ROOT / "results"
BLUE, TEAL, ORANGE, INK = "#244D91", "#008274", "#CC5622", "#172B44"

available = {f.name for f in font_manager.fontManager.ttflist}
cjk = next(
    (
        x
        for x in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "SimSun"]
        if x in available
    ),
    None,
)
if not cjk:
    raise RuntimeError("Install Noto Sans CJK SC or Microsoft YaHei for figure labels.")
mpl.rcParams.update(
    {
        "font.family": [cjk, "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#8393A7",
        "axes.labelpad": 5,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.axisbelow": True,
        "grid.color": "#D8E1EB",
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.9,
        "legend.frameon": False,
        "axes.unicode_minus": True,
    }
)


def export(fig, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    preview = RESULTS / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / (stem + ".pdf"), dpi=360, metadata={"CreationDate": None})
    fig.savefig(preview / (stem + ".png"), dpi=150)
    plt.close(fig)
