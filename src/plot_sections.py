"""Render the two-dimensional FDE study without rerunning the eigensolver."""

import numpy as np
from matplotlib.patches import Rectangle

from graphics import BLUE, CONFIG, INK, ORANGE, RESULTS, TEAL, export, plt

P = CONFIG["paper"]
OUT = RESULTS / "yee"


def load(name):
    return np.genfromtxt(OUT / (name + ".csv"), delimiter=",", names=True)


def section_fields():
    w = P["wire_side_nm"]
    sx, sy = P["vertical_slot_thickness_nm"], P["horizontal_slot_thickness_nm"]
    corners = [(-sx / 2 - w, w + sy), (-sx / 2 - w, 0), (sx / 2, 0), (sx / 2, w + sy)]
    with np.load(OUT / "fields.npz") as data:
        x, y, n, e = [data[key] for key in ["x", "y", "neff", "fields"]]
    fig, axes = plt.subplots(2, 3, figsize=(8.7, 5.45), layout="constrained")
    for i, (geometry, ex, ey) in enumerate(axes):
        geometry.set_facecolor("#E6F0F9")
        geometry.set_title(["(a)  输入 / 输出截面", "(b)  旋转区截面"][i])
        for j, (xx, yy) in enumerate(corners[: 4 - i]):
            geometry.add_patch(Rectangle((xx, yy), w, w, facecolor=BLUE))
            geometry.text(
                xx + w / 2,
                yy + w / 2,
                f"Si {j + 1}",
                color="white",
                va="center",
                ha="center",
            )
        geometry.text(0, -92, "SiO₂", ha="center")
        if i == 1:
            geometry.add_patch(
                Rectangle(
                    corners[-1],
                    w,
                    w,
                    facecolor="none",
                    edgecolor=ORANGE,
                    ls="--",
                    lw=1.2,
                )
            )
            geometry.text(
                (w + sx) / 2,
                1.5 * w + sy,
                "移除",
                color=ORANGE,
                va="center",
                ha="center",
            )
        geometry.set(ylabel="y (nm)", xticks=[-205, 0, 205], yticks=[0, 180, 410])
        peak = abs(e[i]).max()
        for j, ax in enumerate([ex, ey]):
            im = ax.pcolormesh(
                x,
                y,
                abs(e[i, j]) / peak,
                vmin=0,
                vmax=1,
                cmap="inferno",
                shading="flat",
                rasterized=True,
            )
            for origin in corners[:3]:
                ax.add_patch(
                    Rectangle(
                        origin, w, w, facecolor="none", edgecolor="#D6E1FF", lw=0.7
                    )
                )
            ax.set_title(rf"模式 {i + 1}  $|E_{'xy'[j]}|$")
            ax.text(
                0.5,
                0.04,
                rf"$n_{{\rm eff}}={n[i]:.5f}$",
                transform=ax.transAxes,
                color="white",
                ha="center",
                fontsize=9,
            )
            ax.set(xticks=[-205, 0, 205], yticks=[0, 180, 410])
        for ax in [geometry, ex, ey]:
            ax.set(aspect="equal", xlim=(-345, 345), ylim=(-140, 550))
            if i == 1:
                ax.set_xlabel("x (nm)")
    fig.colorbar(
        im, ax=axes[:, 2], label="归一化场幅值（每个模式共用一个峰值）", shrink=0.88
    )
    export(fig, "yee-sections")


def angle_plot():
    data = load("fig3")
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.7), layout="constrained")
    m = CONFIG["plan"]["mode"]
    for i, ax in enumerate(axes):
        ax.set_title(
            [r"(a)  两槽等厚，$t_{s1}=t_{s2}$", r"(b)  固定横槽，$t_{s1}=40$ nm"][i]
        )
        for t, color, marker in zip(
            m["fig3b_ts2_nm"], [BLUE, TEAL, ORANGE], ["o", "s", "^"]
        ):
            s = m["fig3b_ts1_nm"] if i else t
            d = data[(data["ts1_nm"] == s) & (data["ts2_nm"] == t)]
            ax.plot(
                d["h1_nm"],
                d["theta1_deg"],
                color=color,
                marker=marker,
                label=f"{t} nm",
                ms=4,
                lw=1.6,
            )
        ax.axhline(45, color=INK, ls=":", lw=1)
        ax.set(
            xlim=(96, 264),
            ylim=(0, 90),
            xticks=range(100, 261, 40),
            yticks=range(0, 91, 15),
            xlabel=r"上方硅线高度 $h_1$ (nm)",
            ylabel=r"强度比角 $\theta_W$ (°)",
        )
        ax.grid()
        ax.legend(loc="upper right", title=r"$t_{s2}$", title_fontsize=9)
    export(fig, "yee-angle")


def length_plot():
    data, conv, checks = load("fig4"), load("convergence"), load("checks")
    widths, slots = np.unique(data["w_nm"]), np.unique(data["ts_nm"])
    grid = data["half_beat_um"].reshape(len(widths), len(slots))
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.5, 3.8), layout="constrained")
    a.set_title("(a)  双槽等厚的参数扫描")
    im = a.contourf(slots, widths, grid, np.arange(0, 125, 5), cmap="viridis")
    im.set_edgecolor("face")
    lines = a.contour(
        slots, widths, grid, [10, 20, 30, 50, 80], colors="white", linewidths=0.8
    )
    a.clabel(
        lines,
        fontsize=8,
        fmt="%d",
        manual=[(26, 180), (53, 180), (51, 217), (64, 233), (74, 242)],
    )
    a.scatter(50, 180, marker="*", c="white", edgecolors=INK, s=115, lw=0.8, zorder=5)
    a.set(
        xticks=slots,
        xlabel=r"双槽厚度 $t_s$ (nm)",
        ylabel=r"正方形硅线边长 $w_{\rm Si}$ (nm)",
    )
    fig.colorbar(im, ax=a, label=r"半拍长 $L_\pi$ (μm)", pad=0.02)
    b.set_title(r"(b)  固定边长 $w_{\rm Si}=180$ nm")
    d = data[data["w_nm"] == 180]
    b.plot(
        slots, d["half_beat_um"], color=BLUE, marker="o", ms=4, label="二维扫描（6 nm）"
    )
    fine = min(conv["step_nm"])
    target = CONFIG["targets"]
    short = target["short_slot_nm"]
    fine_values = [
        checks[(checks["ts_nm"] == short) & (checks["step_nm"] == fine)][
            "half_beat_um"
        ][0],
        conv[conv["step_nm"] == fine]["half_beat_um"][0],
    ]
    xs = [short, P["vertical_slot_thickness_nm"]]
    ys = [target["short_slot_half_beat_nm"] / 1000, P["rotation_length_nm"] / 1000]
    b.scatter(
        xs,
        fine_values,
        marker="o",
        facecolor="none",
        edgecolor=TEAL,
        s=85,
        lw=1.6,
        label="二维复算（2 nm）",
        zorder=4,
    )
    b.scatter(
        xs,
        ys,
        color=ORANGE,
        marker="x",
        s=43,
        lw=1.7,
        label="Wang 等（2015）",
        zorder=5,
    )
    for x, v, ref in zip(xs, fine_values, ys):
        b.annotate(
            f"{v:.2f} / {ref:g}",
            (x, v),
            xytext=(7, -14),
            textcoords="offset points",
            fontsize=8.5,
        )
    b.set(xlim=(16, 84), ylim=(3, 36), xticks=slots, xlabel=r"双槽厚度 $t_s$ (nm)")
    b.yaxis.tick_right()
    b.yaxis.set_label_position("right")
    b.set_ylabel(r"半拍长 $L_\pi$ (μm)")
    b.grid()
    b.legend(loc="upper left")
    export(fig, "yee-half-beat")


if __name__ == "__main__":
    section_fields()
    angle_plot()
    length_plot()
