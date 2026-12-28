"""Rebuild comparison plots from the checked research archives without a solver."""

import argparse
import warnings

import numpy as np

from archive import combined
from compare import check_set
from geometry import HERE
from tolerance import read_study

# isort: split
from graphics import INK, plt

STYLES = {
    "E": ("#778398", "o", (0, (2, 2)), "E   原三级"),
    "Q": ("#72429D", "s", (0, (5, 2)), "Q   低损耗"),
    "G": ("#B7501C", "^", (0, (7, 2, 2, 2)), "G   分级补偿"),
    "P": ("#275592", "D", (0, (4, 1)), "P   线宽补偿"),
    "H": ("#007962", "o", "-", "H   第三级缩短"),
}
ORDER = ["Q", "G", "P", "H"]
THRESHOLD = "#A43743"


def chart(title, subtitle, rows, keys):
    fig, axes = plt.subplots(rows, 2, figsize=(12.4, 1.9 + rows * 3.65), squeeze=False)
    fig.subplots_adjust(
        left=0.077,
        right=0.974,
        bottom=0.91 / (1.9 + 3.65 * rows),
        top=1 - 1.28 / (1.9 + 3.65 * rows),
        wspace=0.22,
        hspace=0.54,
    )
    fig.text(
        0.036, 1 - 0.18 / fig.get_figheight(), title, size=16, weight="bold", va="top"
    )
    fig.text(
        0.036,
        1 - 0.58 / fig.get_figheight(),
        subtitle,
        size=10,
        color="#465671",
        va="top",
    )
    handles = []
    for key in keys:
        color, marker, ls, label = STYLES[key]
        handles.append(
            plt.Line2D([], [], color=color, marker=marker, ls=ls, label=label, ms=5)
        )
    fig.legend(
        handles=handles,
        ncol=len(keys),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.004),
        handlelength=3,
        fontsize=10,
        columnspacing=2.2,
    )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=0.7)
        ax.tick_params(length=3)
    return fig, axes.flat


def line(ax, k, x, y, **kwargs):
    color, marker, ls, _ = STYLES[k]
    ax.plot(
        x,
        y,
        color=color,
        ls=ls,
        marker=marker,
        ms=4.5,
        mec="white",
        mew=0.5,
        lw=2,
        **kwargs,
    )


def reference(ax, level=20):
    ax.axhline(level, color=THRESHOLD, lw=1.1, ls=(0, (3, 3)), zorder=1)


def save(fig, name):
    # Check that every visible label fits in the image, even with a fallback CJK font.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in fig.findobj(plt.Text):
        if t.get_visible() and t.get_text() and t.get_window_extent(renderer).width:
            bbox = t.get_window_extent(renderer)
            if not fig.bbox.contains(*bbox.min) or not fig.bbox.contains(*bbox.max):
                raise ValueError(f"label outside figure: {t.get_text()}")
    fig.savefig(HERE / (name + ".png"), dpi=170, facecolor="white")
    plt.close(fig)


def mode():
    d = read_study(True, True)
    fine = d[d.mesh == 2]
    fig, (a, b) = chart(
        "双模估计    |    两个方向的联合加工误差",
        "每个点取 1530、1550、1565 nm 和两种输入中的最低 ER。红色虚线为 20 dB，连线仅用于辨识采样顺序。",
        1,
        ["E", *ORDER],
    )
    for key in ["E", *ORDER]:
        v = fine[fine.design == key].sort_values("dh")
        line(a, key, v.dh, v.min_er_db)
    a.set_title("沿两条误差路径取样，MODE 网格 2 nm", loc="left")
    a.set(
        xlabel="上层厚度偏差 Δh（nm）",
        ylabel="最低 ER（dB）",
        xticks=np.arange(-2, 2.01, 0.5),
    )
    a.set_xticklabels(
        ["−2 (V)", "−1.5", "−1", "−0.5", "0 (N)", "0.5", "1", "1.5", "2 (X)"]
    )
    a.set_ylim(15, max(36, fine.min_er_db.max() + 1.5))
    reference(a)
    a.axvline(0, color="#7E8A9D", lw=0.7, ls=":", zorder=1)
    x = np.arange(len(STYLES))
    for offset, mesh in [(-0.14, 4), (0.14, 2)]:
        for j, key in enumerate(["E", *ORDER]):
            s = d[(d.design == key) & (d.mesh == mesh)]
            y = s.min_er_db.min()
            b.scatter(
                j + offset,
                y,
                s=45,
                marker="s" if mesh == 4 else "o",
                color=STYLES[key][0],
            )
            b.annotate(
                f"{y:.2f}",
                (j + offset, y),
                xytext=(0, 8 if offset > 0 else -14),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color=INK,
            )
    b.set(
        xticks=x,
        xticklabels=["E", *ORDER],
        xlim=(-0.55, len(x) - 0.45),
        ylabel="最低 ER（dB）",
        xlabel="方形为 4 nm 网格的 45 组，圆形为 2 nm 网格的 17 组",
    )
    b.set_ylim(
        d.min_er_db.min() - 0.65,
        d.groupby(["design", "mesh"]).min_er_db.min().max() + 0.75,
    )
    b.set_title("各自误差集的最差值，取样范围不同", loc="left")
    reference(b)
    save(fig, "tolerance")


def fdtd():
    band, _ = combined()
    grids = [15, 12, 10]
    d = check_set(band, ORDER, ["N", "V", "X"], grids)
    fig, (a, b, c, e) = chart(
        "三维 FDTD    |    消光比和插入损耗",
        "上排取 TE、TM 两种输入中的较低 ER。下排包含标称 N 和误差 V、X，每档网格每个结构各 216 点。红色虚线为 ER 门槛。",
        2,
        ORDER,
    )
    for axis, case, title in [
        (a, "V", "V   上层减薄 2 nm，层间槽加宽 2 nm"),
        (b, "X   上层增厚 2 nm，横向槽加宽 2 nm"),
    ]:
        subset = d[(d.case == case) & (d.xy == 10)]
        for key in ORDER:
            y = subset[subset.design == key].groupby("lambda_nm").er_db.min()
            line(axis, key, y.index, y, markevery=5)
        axis.set(
            xlabel="波长（nm），横向网格 10 nm",
            ylabel="较低 ER（dB）",
            xticks=range(1530, 1566, 5),
        )
        axis.set_title(title, loc="left")
        reference(axis)
    limits = [
        min(a.get_ylim()[0], b.get_ylim()[0], 19.8),
        max(a.get_ylim()[1], b.get_ylim()[1], 20.2),
    ]
    for axis in (a, b):
        axis.set_ylim(limits)
    for key in ORDER:
        sub = d[d.design == key].groupby("xy")
        line(c, key, range(3), sub.er_db.min().loc[grids])
        line(e, key, range(3), sub.il_db.max().loc[grids])
    reference(c)
    c.set_title("三工况最低 ER 随横向网格变化", loc="left")
    c.set_ylabel("最低 ER（dB）")
    e.set_title("三工况最大 IL 随横向网格变化", loc="left")
    e.set_ylabel("最大 IL（dB）")
    for axis in (c, e):
        axis.set(
            xticks=range(3),
            xticklabels=grids,
            xlabel="横向网格上限（nm），纵向固定 20 nm",
            xlim=(-0.12, 2.12),
        )
    save(fig, "fdtd")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plots", choices=["mode", "fdtd"], nargs="+")
    warnings.filterwarnings("error", message="Glyph .* missing from font")
    for item in cli.parse_args().plots:
        {"mode": mode, "fdtd": fdtd}[item]()
