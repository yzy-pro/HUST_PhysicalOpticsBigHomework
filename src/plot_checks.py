"""Plot saved Lumerical checks and ideal phase screening, without a license."""

import argparse

import numpy as np

from graphics import BLUE, CONFIG, INK, ORANGE, RESULTS, TEAL, export, plt

P = CONFIG["paper"]
T = CONFIG["targets"]


def read(path):
    return np.genfromtxt(RESULTS / path, delimiter=",", names=True)


def compare():
    mode = read("mode/modes.csv")
    ref = read("yee/convergence.csv")
    checks = read("yee/checks.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.45), layout="constrained")
    for i, (gap, target) in enumerate(
        [
            (P["vertical_slot_thickness_nm"], P["rotation_length_nm"]),
            (T["short_slot_nm"], T["short_slot_half_beat_nm"]),
        ]
    ):
        ax = axes[i]
        a = mode[mode["slot_nm"] == gap]
        b = (
            ref[ref["box_nm"] == CONFIG["plan"]["yee"]["box_nm"]]
            if i == 0
            else checks[
                (checks["ts_nm"] == gap) & (checks["w_nm"] == P["wire_side_nm"])
            ]
        )
        ax.set_title(f"({'ab'[i]})  双槽厚度 {gap} nm")
        ax.axhline(target / 1000, ls=":", color=INK, label=f"文献 {target / 1000:g} μm")
        for d, color, label, marker in [
            (a, TEAL, "MODE", "o"),
            (b, BLUE, "自编 Yee", "s"),
        ]:
            ax.plot(
                d["step_nm"], d["half_beat_um"], color=color, marker=marker, label=label
            )
        ax.set(
            xlabel="局部网格设定 (nm)",
            ylabel="半拍长 (μm)",
            xticks=[6, 4, 2],
            xlim=(6.6, 1.4),
        )
        ax.grid()
        ax.legend(loc="lower right" if i == 0 else "center right", fontsize=8)
    export(fig, "mode-check")


def screen():
    d = read("yee/phase_summary.csv")
    f = read("yee/phase_screen.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.3, 3.5), layout="constrained")
    left.set_title("(a)  波导色散引起的半拍长变化")
    right.set_title("(b)  固定光轴 45°，忽略界面损耗")
    for h, color, marker in [(6, BLUE, "o"), (4, TEAL, "s")]:
        s = d[d["step_nm"] == h]
        w = f[(f["step_nm"] == h) & (f["length_nm"] == P["rotation_length_nm"])]
        left.plot(w["lambda_nm"], w["half_beat_um"], color=color, label=f"Yee {h} nm")
        right.plot(
            s["length_nm"] / 1000,
            s["min_ideal_pce"] * 100,
            marker=marker,
            color=color,
            label=f"Yee {h} nm",
        )
    left.axhline(
        P["rotation_length_nm"] / 1000, ls=":", color=INK, label="文献器件长度"
    )
    left.set(xlabel="波长 (nm)", ylabel="半拍长 (μm)")
    right.axvline(P["rotation_length_nm"] / 1000, ls=":", color=INK)
    right.set(xlabel="旋转区长度 (μm)", ylabel="C 波段最低理想 PCE (%)")
    right.ticklabel_format(useOffset=False, axis="y")
    for ax in [left, right]:
        ax.grid()
        ax.legend()
    export(fig, "phase-screen")


def projection():
    r = read("mode/projection.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.3, 3.64), layout="constrained")
    left.set_title("(a)  改变左上硅线高度")
    left.plot(r["h1_nm"], r["alpha_deg"], "o-", color=TEAL)
    left.axhline(45, ls=":", color=INK)
    left.set(xlabel=r"高度 $h_1$ (nm)", ylabel=r"TE 投影角 $\alpha_{\rm eff}$ (°)")
    right.set_title("(b)  两模投影估计，固定 18.9 μm")
    for pol, style, color in [("TE", "o-", BLUE), ("TM", "s--", ORANGE)]:
        right.plot(
            r["alpha_deg"],
            r[pol.lower() + "_pce"] * 100,
            style,
            color=color,
            label=f"{pol} 输入",
            ms=5,
        )
    right.set(
        xlabel=r"TE 投影角 $\alpha_{\rm eff}$ (°)",
        ylabel="两模估计 PCE (%)",
        ylim=(55, 104),
    )
    right.legend(loc="lower center")
    for ax in (left, right):
        ax.grid()
    export(fig, "mode-projection")


def band_samples(wl, er, threshold, center):
    """Contiguous passing samples around the design wavelength, not fitted edges."""
    if not np.all(np.diff(wl) > 0):
        raise ValueError("Expected ascending wavelengths")
    good = np.all(np.asarray(er) > threshold, axis=0)
    i = int(np.argmin(abs(wl - center)))
    if not np.isclose(wl[i], center):
        raise ValueError("Missing design wavelength")
    if not good[i]:
        return None
    left = right = i
    while left > 0 and good[left - 1]:
        left -= 1
    while right + 1 < len(wl) and good[right + 1]:
        right += 1
    return wl[left], wl[right]


def spectra():
    wl = None
    ers = []
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.3, 3.65), layout="constrained")
    left.set_title("(a)  输出两基模消光比")
    right.set_title("(b)  前向导模插入损耗")
    for pol, color, ls in [("TE", BLUE, "-"), ("TM", ORANGE, "--")]:
        r = read(f"fdtd/device_{P['rotation_length_nm']}_{pol}_d15_z30.csv")
        for ax, metric in [(left, "er_db"), (right, "il_db")]:
            ax.plot(r["lambda_nm"], r[metric], color=color, ls=ls, label=f"{pol} 输入")
        if wl is not None:
            np.testing.assert_allclose(wl, r["lambda_nm"])
        wl = r["lambda_nm"]
        ers.append(r["er_db"])
        mask = (wl >= T["c_band_nm"][0] - 1e-6) & (wl <= T["c_band_nm"][1] + 1e-6)
        print(
            pol, "C-band max IL", max(r["il_db"][mask]), "min PCE", min(r["pce"][mask])
        )
    print(
        "Common passing samples",
        band_samples(wl, ers, T["er_threshold_db"], P["wavelength_nm"]),
    )
    left.axhline(T["er_threshold_db"], ls=":", color=INK, label="20 dB 判据")
    right.axhline(
        CONFIG["plan"]["optimization"]["max_il_db"], ls=":", color=INK, label="项目约束"
    )
    for ax, y in [(left, "ER (dB)"), (right, "IL (dB)")]:
        ax.axvspan(*T["c_band_nm"], color=TEAL, alpha=0.11)
        ax.grid()
        ax.set(xlabel="波长 (nm)", ylabel=y, xlim=(1400, 1700))
        ax.legend()
    export(fig, "fdtd-pilot")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "plots", nargs="+", choices=["mode", "phase", "projection", "fdtd"]
    )
    for name in parser.parse_args().plots:
        {"mode": compare, "projection": projection, "phase": screen, "fdtd": spectra}[
            name
        ]()
