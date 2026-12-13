"""Ideal two-mode theory; no eigenmode data or fitted loss is used."""

import numpy as np

from graphics import BLUE, CONFIG, INK, ORANGE, RESULTS, TEAL, export, plt


def pce(alpha_deg, length_ratio):
    """Two-mode output fraction, ideal axes in degrees, length in half-beats."""
    a = np.radians(2 * np.asarray(alpha_deg))
    phase = np.pi * np.asarray(length_ratio)
    return (np.sin(a) * np.sin(phase / 2)) ** 2


def main():
    out = RESULTS / "theory"
    out.mkdir(parents=True, exist_ok=True)
    lp = CONFIG["paper"]["rotation_length_nm"] / 1000  # literature half-beat, um
    threshold = CONFIG["targets"]["er_threshold_db"]
    eta_min = 1 / (1 + 10 ** (-threshold / 10))
    da = np.degrees(np.arccos(np.sqrt(eta_min))) / 2
    dl = 2 * lp * np.arccos(np.sqrt(eta_min)) / np.pi
    angles = np.arange(901) / 10
    lengths = np.linspace(0, 2 * lp, 757)
    samples = [45, 30, 15]
    np.savetxt(
        out / "angle.csv",
        np.c_[angles, pce(angles, 1)],
        delimiter=",",
        header="axis_deg,pce_fraction_at_half_beat",
        comments="",
        fmt="%.10g",
    )
    np.savetxt(
        out / "length.csv",
        np.column_stack([lengths] + [pce(a, lengths / lp) for a in samples]),
        delimiter=",",
        fmt="%.10g",
        comments="",
        header="length_um," + ",".join(f"pce_fraction_{a}deg" for a in samples),
    )

    fig, (a, b) = plt.subplots(1, 2, figsize=(8.25, 3.65), layout="constrained")
    a.set_title(r"(a)  固定长度 $L=L_\pi$")
    a.plot(angles, pce(angles, 1) * 100, color=BLUE)
    a.scatter(samples, pce(samples, 1) * 100, c=[BLUE, TEAL, ORANGE], s=30, zorder=5)
    a.axvline(45, ls=":", lw=1, color=INK)
    a.annotate("45°，100%", (45, 100), (56, 98), fontsize=9, va="center")
    a.set(
        xlim=(0, 90), xticks=np.arange(0, 91, 15), xlabel=r"本征轴方位角 $\alpha$ (°)"
    )
    b.set_title(rf"(b)  改变传播长度，$L_\pi={lp:g}\ \mathrm{{\mu m}}$")
    for alpha, color, style in zip(samples, [BLUE, TEAL, ORANGE], ["-", "--", "-."]):
        b.plot(
            lengths,
            pce(alpha, lengths / lp) * 100,
            style,
            color=color,
            label=rf"$\alpha={alpha}^\circ$",
        )
    b.axvline(lp, ls=":", color=INK, lw=1)
    b.legend(loc="upper left", handlelength=1.8, borderaxespad=0.3)
    b.set(
        xlim=(0, 2 * lp),
        xticks=[0, 5, 10, lp, 28, 33, 2 * lp],
        xlabel=r"传播长度 $L$ (μm)",
    )
    for ax in (a, b):
        ax.set(ylim=(0, 107), yticks=range(0, 101, 20), ylabel="理想偏振转换效率 (%)")
        ax.grid()
    export(fig, "theory-curves")

    fig, (a, b) = plt.subplots(1, 2, figsize=(8.25, 3.8), layout="constrained")
    a.set_title("(a)  角度和长度的共同作用")
    z = pce(angles[:, None], lengths / lp) * 100
    np.savez_compressed(
        out / "joint.npz", axis_deg=angles, length_um=lengths, pce=z / 100
    )
    cf = a.imshow(
        z, origin="lower", extent=(0, 2 * lp, 0, 90), aspect="auto", cmap="viridis"
    )
    contours = a.contour(
        lengths, angles, z, [25, 50, 75, 95], colors="white", linewidths=0.8
    )
    a.clabel(contours, fontsize=8, fmt="%d%%")
    fig.colorbar(cf, ax=a, ticks=range(0, 101, 25), label="理想 PCE (%)", pad=0.02)
    a.set(xticks=[0, lp / 2, lp, 1.5 * lp, 2 * lp], yticks=np.arange(0, 91, 15))
    b.set_title(rf"(b)  峰值附近：$\mathrm{{ER}}>{threshold:g}$ dB")
    focus_l = np.linspace(lp - 1.35 * dl, lp + 1.35 * dl, 301)
    focus_a = np.linspace(45 - 1.35 * da, 45 + 1.35 * da, 301)
    focus = pce(focus_a[:, None], focus_l / lp)
    b.contourf(focus_l, focus_a, focus, [eta_min, 1.0], colors=["#C8EDE7"])
    b.contour(focus_l, focus_a, focus, [eta_min], colors=TEAL, linewidths=1.6)
    b.axhline(45, ls=":", color=INK, lw=1)
    b.axvline(lp, ls=":", color=INK, lw=1)
    b.scatter([lp], [45], c=ORANGE, s=28, zorder=5)
    b.text(lp, 45 - 0.43 * da, f"PCE > {eta_min:.2%}", ha="center", fontsize=9)
    b.set(xticks=np.round([lp - dl, lp, lp + dl], 2), yticks=range(42, 49))
    b.yaxis.tick_right()
    b.yaxis.set_label_position("right")
    for ax in (a, b):
        ax.set(xlabel=r"传播长度 $L$ (μm)", ylabel=r"本征轴方位角 $\alpha$ (°)")
    export(fig, "theory-tolerance")
    print(
        f"ER > {threshold:g} dB: at Lpi, {45 - da:.4f} < alpha < {45 + da:.4f} deg; "
        f"at 45 deg, {lp - dl:.4f} < L < {lp + dl:.4f} um"
    )


if __name__ == "__main__":
    main()
