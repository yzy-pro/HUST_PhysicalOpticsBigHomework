"""Plot the geometry used by the two-mode sweep and the independent FDTD test."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

from graphics import BLUE, INK, ORANGE, TEAL, export, plt
from lum_geometry import API, start, wires
from lumerical_fdtd import shoulders, transition_name
from screen_transition import BASE, CORES, NM, OPT, PLAN, SIDES, P, T, compare, screen
from validate_fdtd import (
    COARSE,
    FINE,
    OUT,
    POLS,
    TARGET,
    V,
    audit_mesh,
    center,
    check_reprojection,
    load,
    read_spectrum,
    select_points,
    summarize,
    write_csv,
)


def geometry(chosen):
    width, length = chosen["side_nm"], chosen["total_nm"]
    pattern = list(wires(P["vertical_slot_thickness_nm"]))
    block = next(shoulders(length, width))
    fig, axes = plt.subplots(1, 3, figsize=(8.1, 3.0), layout="constrained")
    for ax, extra, title in zip(
        axes,
        [[pattern[-1]], [block], []],
        [
            "四线端口",
            f"过渡段：{T / 1000:g} μm",
            f"三线段：{chosen['core_nm'] / 1000:g} μm",
        ],
        strict=True,
    ):
        ax.set(
            aspect="equal",
            xlim=(-245, 245),
            ylim=(-40, 450),
            xticks=[-205, 0, 205],
            yticks=[0, 180, 410],
            title=title,
            xlabel="x (nm)",
        )
        ax.set_facecolor("#EEF4F9")
        for rect in [*pattern[:3], *extra]:
            x, y = [(rect[q] - rect[q + "_span"] / 2) / NM for q in "xy"]
            side = rect["x_span"] / NM
            ax.add_patch(
                Rectangle((x, y), side, side, color=ORANGE if rect == block else BLUE)
            )
            if rect == block:
                ax.text(
                    x + side / 2,
                    y + side / 2,
                    f"{width}\nnm",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                )
    axes[0].set_ylabel("y (nm)")
    export(fig, "step-sections")


def sweep(rows, chosen):
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(8.8, 3.9),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 1]},
    )
    matrix = (
        np.array([r["min_pce"] for r in rows if r["side_nm"]]).reshape(
            len(SIDES), len(CORES)
        )
        * 100
    )
    im = a.imshow(
        matrix, origin="lower", aspect="auto", cmap="viridis", interpolation="none"
    )
    a.set(
        xticks=range(0, len(CORES), 5),
        xticklabels=[f"{v / 1000:.1f}" for v in CORES[::5]],
        yticks=range(len(SIDES)),
        yticklabels=SIDES,
        xlabel="三线段长度 (μm)",
        ylabel="台阶边长 (nm)",
        title="(a)  双输入最低 PCE (%)",
    )
    a.scatter(
        CORES.index(chosen["core_nm"]),
        SIDES.index(chosen["side_nm"]),
        marker="*",
        s=105,
        c=INK,
    )
    fig.colorbar(im, ax=a, shrink=0.85)
    opt = [
        max([r for r in rows if r["side_nm"] == w], key=lambda r: r["min_pce"])
        for w in SIDES
    ]
    b.plot(
        SIDES,
        [r["max_il_db"] for r in opt],
        "-o",
        color=TEAL,
        label="各边长的入选长度",
    )
    b.scatter(
        chosen["side_nm"],
        chosen["max_il_db"],
        marker="*",
        s=115,
        c=INK,
        zorder=4,
        label="选入三维复核",
    )
    b.axhline(rows[0]["max_il_db"], color=BLUE, ls="--", label="突变基准")
    b.axhline(OPT["max_il_db"], color=ORANGE, ls=":", label="项目上限")
    b.set(
        xlabel="台阶边长 (nm)",
        ylabel="最大估计 IL (dB)",
        title="(b)  两档网格中较高的估计损耗",
        xticks=SIDES,
    )
    b.grid()
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.54, 0.66),
        fontsize=8,
        frameon=True,
        framealpha=1,
        edgecolor="none",
    )
    export(fig, "step-screen")


def step_spectrum(chosen, pol, xy, suffix=""):
    name = transition_name(chosen["total_nm"], pol, xy, V["dz_nm"], chosen["side_nm"])
    return read_spectrum(OUT / (name + suffix + ".csv"))


def grid_check(chosen):
    """Separate pairwise differences at each input/wavelength from worst-case statistics."""
    stats, centers, differences = [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(8.65, 3.7), layout="constrained")
    wl = OPT["coarse_wavelengths_nm"]
    for xy, color in [(COARSE, BLUE), (FINE, ORANGE)]:
        base = [load(BASE, p, xy) for p in POLS]
        step = [step_spectrum(chosen, p, xy) for p in POLS]
        for length, side, pair in [
            (BASE, 0, base),
            (chosen["total_nm"], chosen["side_nm"], step),
        ]:
            case = {"xy_nm": xy, "length_nm": length, "side_nm": side}
            stats.append({**case, **summarize(pair)})
            for pol, d in zip(POLS, pair, strict=True):
                sample = center(d)
                centers.append(
                    {
                        **case,
                        "input": pol,
                        **{
                            k: sample[k]
                            for k in (
                                "target",
                                "residual",
                                "reflected",
                                "pce",
                                "er_db",
                                "il_db",
                            )
                        },
                    }
                )
        for pol, ref, test, style in zip(POLS, base, step, ("o-", "s--"), strict=True):
            np.testing.assert_allclose(
                ref["lambda_nm"], test["lambda_nm"], rtol=0, atol=1e-6
            )
            idx = select_points(ref["lambda_nm"], wl)
            gain = 100 * (test["pce"][idx] - ref["pce"][idx])
            saving = ref["il_db"][idx] - test["il_db"][idx]
            for w, g, v in zip(wl, gain, saving, strict=True):
                differences.append(
                    {
                        "xy_nm": xy,
                        "input": pol,
                        "lambda_nm": w,
                        "pce_gain_pp": g,
                        "il_reduction_db": v,
                    }
                )
            for ax, values in zip(axes, (gain, saving), strict=True):
                ax.plot(
                    wl,
                    values,
                    style,
                    color=color,
                    ms=4,
                    mfc="white" if pol == "TM" else color,
                    label=f"{xy} nm，{pol}",
                )
    write_csv("step_grid", stats)
    write_csv("step_grid_center", centers)
    write_csv("step_grid_gain", differences)
    axes[0].axhline(0, color=INK, lw=1, ls=":")
    for ax, title, label in zip(
        axes,
        ["(a)  转换效率之差：台阶减基准", "(b)  插损减少量：基准减台阶"],
        ["PCE 变化（百分点）", "IL 减少量 (dB)"],
        strict=True,
    ):
        ax.set(title=title, xlabel="波长 (nm)", ylabel=label, xticks=wl)
        ax.grid()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    export(fig, "step-grid")


def validate(chosen, spectral=False):
    length, width = chosen["total_nm"], chosen["side_nm"]
    pair = [step_spectrum(chosen, p, COARSE) for p in POLS]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.65, 3.65), layout="constrained")
    stats = []
    basis_rows = []
    for label, duo, color, marker in [
        ("突变基准", [load(BASE, p) for p in POLS], BLUE, "o"),
        ("单台阶方案", pair, TEAL, "s"),
    ]:
        step = duo is pair
        stats.append(
            {
                "length_nm": length if step else BASE,
                "side_nm": width if step else 0,
                **summarize(duo),
            }
        )
        print(stats[-1])
        if spectral:
            basis_rows.append({"basis": "fixed", **stats[-1]})
            projected = []
            for pol, ref in zip(POLS, duo, strict=True):
                if step:
                    spec = step_spectrum(chosen, pol, COARSE, "_spectral")
                else:
                    spec = load(BASE, pol, suffix="_spectral")
                check_reprojection(spec, ref, pol)
                projected.append(spec)
            basis_rows.append(
                {"basis": "spectral", **stats[-1], **summarize(projected)}
            )
            print(basis_rows[-1])
        for pol, d in zip(POLS, duo, strict=True):
            print(
                label,
                pol,
                {
                    k: round(float(center(d)[k]), 8)
                    for k in [
                        "target",
                        "residual",
                        "pce",
                        "er_db",
                        "il_db",
                        "reflected",
                    ]
                },
            )
        wl = duo[0]["lambda_nm"]
        for ax, key, fn in [(a, "er_db", np.minimum), (b, "il_db", np.maximum)]:
            ax.plot(
                wl,
                fn(duo[0][key], duo[1][key]),
                label=label,
                color=color,
                marker=marker,
                markevery=6,
                ms=3,
            )
    write_csv("step_comparison", stats)
    if spectral:
        write_csv("step_basis_comparison", basis_rows)
    a.axhline(TARGET["er_threshold_db"], color=INK, ls=":")
    b.hlines(
        OPT["max_il_db"],
        *TARGET["c_band_nm"],
        color=ORANGE,
        lw=2,
        ls="--",
        label="C 波段上限",
    )
    for ax, y, title in [
        (a, "ER (dB)", "(a)  双输入中较低的消光比"),
        (b, "IL (dB)", "(b)  双输入中较高的插入损耗"),
    ]:
        ax.grid()
        ax.set(title=title, xlabel="波长 (nm)", ylabel=y, xlim=(wl[0], wl[-1]))
        ax.axvspan(*TARGET["c_band_nm"], color=TEAL, alpha=0.10)
        ax.legend(loc="lower center" if ax == a else "upper right")
    export(fig, "step-fdtd")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fdtd", action="store_true")
    parser.add_argument(
        "--fine",
        action="store_true",
        help="Compare fixed-basis spectra on both transverse grids",
    )
    parser.add_argument(
        "--spectral",
        action="store_true",
        help="Also compare the per-wavelength reprojected FDTD data",
    )
    parser.add_argument(
        "--mesh",
        action="store_true",
        help="Check CAD grids for the candidate and all reference runs",
    )
    parser.add_argument("--api", type=Path, default=API)
    args = parser.parse_args()
    rows, chosen = compare([screen(step) for step in PLAN["mode_steps_nm"]])
    geometry(chosen)
    sweep(rows, chosen)
    if args.fdtd or args.spectral:
        validate(chosen, args.spectral)
    if args.fine:
        grid_check(chosen)
    if args.mesh:
        with start("FDTD", args.api) as app:
            audit_mesh(app, chosen, fine=args.fine)
