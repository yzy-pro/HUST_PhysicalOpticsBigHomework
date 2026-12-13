"""Summarize measured FDTD sweeps only. Never fill missing samples with theory."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

from graphics import BLUE, CONFIG, INK, ORANGE, RESULTS, TEAL, export, plt
from lum_geometry import API, NM, start, wires
from lumerical_fdtd import transition_name
from plot_checks import band_samples

OUT = RESULTS / "fdtd"
P = CONFIG["paper"]
TARGET = CONFIG["targets"]
V = CONFIG["plan"]["validation"]
OPT = CONFIG["plan"]["optimization"]
SHORT, BASE = V["shortlist_nm"]
COARSE, FINE = V["coarse_xy_nm"], V["fine_xy_nm"]
POLS = ("TE", "TM")


def name(length, pol, xy=COARSE):
    if BASE != P["rotation_length_nm"] or length not in OPT["length_candidates_nm"]:
        raise ValueError(
            "Validation lengths inconsistent with benchmark or search grid"
        )
    suffix = "" if (length, xy) == (BASE, COARSE) else "_diag"
    return f"device_{length}_{pol}_d{xy}_z{V['dz_nm']}{suffix}"


def write_csv(stem, rows):
    with (OUT / (stem + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def load(length, pol, xy=COARSE, suffix=""):
    return read_spectrum(OUT / (name(length, pol, xy) + suffix + ".csv"))


def read_spectrum(path):
    d = np.genfromtxt(path, names=True, delimiter=",")
    np.testing.assert_allclose(
        d["lambda_nm"], np.arange(1400, 1701, 5), atol=1e-6, rtol=0
    )
    if not np.all(d["status"] == 2):
        raise ValueError("Incomplete run: auto-shutoff not reached")
    if not np.all(
        np.isfinite([d[k] for k in ("lambda_nm", "pce", "er_db", "il_db", "net_flux")])
    ):
        raise ValueError("Non-finite FDTD result")
    np.testing.assert_allclose(
        d["target"] + d["residual"], 10 ** (-d["il_db"] / 10), rtol=1e-8
    )
    np.testing.assert_allclose(d["pce"], 1 / (1 + 10 ** (-d["er_db"] / 10)), rtol=1e-8)
    np.testing.assert_allclose(
        d["target"], d["pce"] * (d["target"] + d["residual"]), rtol=1e-8
    )
    return d


def select_points(wl, request):
    delta = abs(np.asarray(request)[:, None] - np.asarray(wl)[None, :])
    if not np.all(np.sum(delta < 1e-5, axis=1) == 1):
        raise ValueError("Expected exactly one sample per requested wavelength")
    return np.argmin(delta, axis=1)


def crossing_bounds(wl, er, threshold, center_nm):
    """Intersection of the two center-containing bands, each linear in ER (dB).

    Do not extrapolate a censored edge, fit an envelope across a mode swap,
    or join disconnected lobes.
    """
    bands = []
    for values in er:
        span = band_samples(wl, [values], threshold, center_nm)
        if span is None:
            return None
        first, last = select_points(wl, span)

        def edge(i, j, values=values):
            if j < 0 or j >= len(wl):
                return None
            return wl[i] + (wl[j] - wl[i]) * (values[i] - threshold) / (
                values[i] - values[j]
            )

        bands.append((edge(first, first - 1), edge(last, last + 1)))
    return (
        max((b[0] for b in bands if b[0] is not None), default=None),
        min((b[1] for b in bands if b[1] is not None), default=None),
    )


def summarize(pair):
    if len(pair) != 2:
        raise ValueError("Expected TE and TM runs")
    wl = pair[0]["lambda_nm"]
    np.testing.assert_allclose(wl, pair[1]["lambda_nm"], rtol=1e-9)
    if not np.all(np.diff(wl) > 0):
        raise ValueError("Need both inputs on an ascending wavelength grid")
    idx = select_points(wl, OPT["coarse_wavelengths_nm"])
    er = np.stack([d["er_db"] for d in pair])
    band = band_samples(wl, er, TARGET["er_threshold_db"], P["wavelength_nm"])
    summary = {}
    for key, extreme in [("pce", np.argmin), ("il_db", np.argmax)]:
        values = np.stack([d[key][idx] for d in pair])
        i, j = np.unravel_index(extreme(values), values.shape)
        summary[key] = values[i, j]
        summary[key + "_nm"] = wl[idx[j]]
        summary[key + "_input"] = POLS[i]
    for field, fn in [("er_db", np.min), ("reflected", np.max)]:
        summary[field] = fn([d[field][idx] for d in pair])
    summary["max_lr_db"] = reflection_loss(summary["reflected"])
    summary["il_ok"] = summary["il_db"] <= OPT["max_il_db"]
    summary["band_lo_nm"], summary["band_hi_nm"] = band if band else (None, None)
    bounds = crossing_bounds(wl, er, TARGET["er_threshold_db"], P["wavelength_nm"])
    summary["left_est_nm"], summary["right_est_nm"] = bounds if bounds else (None, None)
    return summary


def center(d):
    return d[select_points(d["lambda_nm"], [P["wavelength_nm"]])[0]]


def reflection_loss(ratio):
    r = np.asarray(ratio)
    if not np.all((r >= 0) & (r < 1)):
        raise ValueError("Reflected power fraction must lie in [0,1)")
    return -10 * np.log1p(-r) / np.log(10)


def comparison():
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.6), layout="constrained")
    a.set_title("(a)  两种输入中较低的 PCE")
    b.set_title("(b)  两种输入中较高的插损")
    stats = []
    for length, color, mark in [(BASE, BLUE, "o"), (SHORT, ORANGE, "s")]:
        pair = [load(length, p) for p in POLS]
        s = {"length_nm": length, **summarize(pair)}
        stats.append(s)
        print(s)
        wl = np.array(OPT["coarse_wavelengths_nm"])
        idx = select_points(pair[0]["lambda_nm"], wl)
        for ax, key, fn, factor in [(a, "pce", np.min, 100), (b, "il_db", np.max, 1)]:
            y = fn([r[key][idx] for r in pair], axis=0) * factor
            ax.plot(
                wl, y, color=color, label=f"{length / 1000:g} μm", marker=mark, ms=4
            )
    a.set_ylabel("PCE (%)")
    b.set_ylabel("IL (dB)")
    for ax in (a, b):
        ax.grid()
        ax.set_xlabel("波长 (nm)")
        ax.ticklabel_format(useOffset=False, axis="y")
        ax.legend()
    export(fig, "fdtd-length")
    write_csv("length_comparison", stats)


def probes(length, pol, xy):
    rows = []
    for dist, suffix in zip(V["probe_offsets_nm"], ["_near", "", "_far"], strict=True):
        d = load(length, pol, xy, suffix)
        r = center(d)
        row = {
            "length_nm": length,
            "input": pol,
            "xy_nm": xy,
            "offset_nm": dist,
            "net_flux": r["net_flux"],
            "guided": r["target"] + r["residual"],
            "pce": r["pce"],
            "il_db": r["il_db"],
            "er_db": r["er_db"],
        }
        print(row)
        rows.append(row)
    return rows


def fields(length, pol, xy):
    with np.load(OUT / (name(length, pol, xy) + ".npz")) as f:
        labels = ["entry", "mid", "exit"]
        peak = max(abs(f[l + "_" + q]).max() for l in labels for q in ["Ex", "Ey"])
        fig, axes = plt.subplots(2, 3, figsize=(8.15, 5.15), layout="constrained")
        diagnostics = []
        for j, l in enumerate(labels):
            x, y = (f[l + "_" + k] / NM for k in "xy")
            z = float(f[l + "_z"]) / NM + length / 2
            wl = 299792458 / float(f[l + "_f"]) / NM
            if not np.isclose(wl, P["wavelength_nm"]):
                raise ValueError(f"Expected design wavelength; got {wl}")
            ix, iy = [
                np.trapezoid(np.trapezoid(abs(f[l + "_" + k]) ** 2, y, axis=1), x)
                for k in ["Ex", "Ey"]
            ]
            diagnostics.append(
                {
                    "plane": l,
                    "z_nm": z,
                    "lambda_nm": wl,
                    "integrated_ey_fraction": iy / (ix + iy),
                }
            )
            for i, q in enumerate(["Ex", "Ey"]):
                ax = axes[i, j]
                data = abs(f[l + "_" + q]) / peak
                im = ax.pcolormesh(
                    x,
                    y,
                    data.T,
                    cmap="inferno",
                    vmin=0,
                    vmax=1,
                    shading="nearest",
                    rasterized=True,
                )
                for w in list(wires(P["vertical_slot_thickness_nm"]))[:3]:
                    side = w["x_span"] / NM
                    ax.add_patch(
                        Rectangle(
                            (w["x"] / NM - side / 2, w["y"] / NM - side / 2),
                            side,
                            side,
                            facecolor="none",
                            edgecolor="white",
                            lw=0.75,
                        )
                    )
                ax.set(
                    aspect="equal",
                    xlim=(-355, 355),
                    ylim=(-150, 560),
                    xticks=[-205, 0, 205],
                    yticks=[0, 180, 410],
                )
                if j == 0:
                    ax.set_ylabel(rf"$|E_{q[1]}|$     $y$ (nm)")
                if i == 0:
                    ax.set_title(rf"$z={z / 1000:.2f}$ μm")
                else:
                    ax.set_xlabel("x (nm)")
            print(l, "z nm", z, "wavelength nm", wl)
        print(diagnostics)
        write_csv(name(length, pol, xy) + "_field_summary", diagnostics)
        fig.colorbar(
            im, ax=axes[:, -1], label="归一化场幅值（六图共用峰值）", shrink=0.84
        )
        export(fig, f"fdtd-fields-{length}-{pol}-d{xy}")


def audit_mesh(app, candidate=None, fine=False):
    """Read solver grid, not nominal max step. The CAD files are never modified."""
    rows = []
    reference = {}
    cases = [(BASE, COARSE, 0), (SHORT, COARSE, 0), (BASE, FINE, 0)]
    if candidate:
        for xy in (COARSE, FINE) if fine else (COARSE,):
            cases.append((candidate["total_nm"], xy, candidate["side_nm"]))
    for length, xy, corner in cases:
        for pol in POLS:
            stem = (
                transition_name(length, pol, xy, V["dz_nm"], corner)
                if corner
                else name(length, pol, xy)
            )
            app.load(str(OUT / (stem + ".fsp")))
            if int(app.getresult("FDTD", "status")) != 2:
                raise ValueError(f"{stem} did not auto-shut off")
            row = {"project": stem}
            for q in "xyz":
                t = app.getresult("FDTD", q).ravel() / NM
                key = (q, xy if q != "z" else length)
                np.testing.assert_allclose(
                    t, reference.setdefault(key, t), atol=1e-5, rtol=0
                )
                row[q + "_cells"] = len(t) - 1
                row["min_d" + q + "_nm"] = np.diff(t).min()
                row["max_d" + q + "_nm"] = np.diff(t).max()
            for wire, edge, position in [
                ("wire4_in", "z max", -length / 2),
                ("wire4_out", "z min", length / 2),
            ]:
                z = app.getnamed(wire, edge) / NM
                np.testing.assert_allclose(z, position, atol=1e-5)
                row[wire + "_grid_distance_nm"] = min(abs(t - z))
            for end, sign, edge in [("in", -1, "z max"), ("out", 1, "z min")]:
                key = f"shoulder_{end}_grid_distance_nm"
                row[key] = None
                if corner:
                    z = app.getnamed("shoulder_" + end, edge) / NM
                    expected = sign * (
                        length / 2 - CONFIG["plan"]["transition"]["shoulder_nm"]
                    )
                    np.testing.assert_allclose(z, expected, atol=1e-5, rtol=0)
                    row[key] = min(abs(t - z))
            for mon in ["inplane", "outplane", "near", "far", "entry", "mid", "exit"]:
                row[mon + "_z_nm"] = (
                    app.getdata(mon, "z") / NM if app.getnamednumber(mon) else None
                )
            for mon, sign in [("inplane", -1), ("outplane", 1)]:
                z = row[mon + "_z_nm"]
                offset = sign * z - length / 2
                # Monitors snap to the axial grid; compare actual planes at equal length.
                np.testing.assert_allclose(
                    z, reference.setdefault((mon, length), z), rtol=0, atol=1e-5
                )
                np.testing.assert_allclose(
                    offset,
                    V["probe_offsets_nm"][1],
                    rtol=0,
                    atol=row["max_dz_nm"] / 2 + 1e-5,
                )
                row[mon + "_offset_nm"] = offset
            print(row)
            rows.append(row)
    stem = "mesh_audit_steps" if candidate else "mesh_audit"
    write_csv(stem + ("_fine" if fine else ""), rows)


def mesh_check():
    """Compare both inputs on the same two transverse grids and reference planes."""
    rows, summary = [], []
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.55, 3.6), layout="constrained")
    for xy, color, style in [(COARSE, BLUE, "-"), (FINE, ORANGE, "--")]:
        pair = [load(BASE, pol, xy) for pol in POLS]
        wl = pair[0]["lambda_nm"]
        stats = {"xy_nm": xy, **summarize(pair)}
        summary.append(stats)
        print(stats)
        for pol, d in zip(POLS, pair, strict=True):
            sample = center(d)
            row = {
                "xy_nm": xy,
                "input": pol,
                **{
                    k: sample[k]
                    for k in ["target", "residual", "pce", "er_db", "il_db"]
                },
            }
            rows.append(row)
            print(row)
        for ax, key, extreme in [(a, "er_db", np.minimum), (b, "il_db", np.maximum)]:
            ax.plot(
                wl,
                extreme(pair[0][key], pair[1][key]),
                style,
                label=f"{xy} nm",
                color=color,
            )
    a.axhline(TARGET["er_threshold_db"], color=INK, lw=1, ls=":")
    for ax, title, y in [
        (a, "(a)  双输入中较低的消光比", "ER (dB)"),
        (b, "(b)  双输入中较高的插入损耗", "IL (dB)"),
    ]:
        ax.set(title=title, ylabel=y, xlabel="波长 (nm)", xlim=(wl[0], wl[-1]))
        ax.grid()
        ax.axvspan(*TARGET["c_band_nm"], color=TEAL, alpha=0.10)
        ax.legend(loc="lower center" if ax == a else "upper right", ncol=2)
    write_csv("xy_center", rows)
    write_csv("xy_comparison", summary)
    export(fig, "fdtd-grid")


def power_budget():
    """Separate the output-plane collection definition from the reflected-mode loss."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.5, 3.6), layout="constrained")
    rows = []
    for length, color, marker in [(BASE, BLUE, "o"), (SHORT, ORANGE, "s")]:
        d = load(length, "TE")
        idx = select_points(d["lambda_nm"], OPT["coarse_wavelengths_nm"])
        c = d[idx]
        lr = reflection_loss(c["reflected"])
        flux_il = -10 * np.log10(c["net_flux"])
        if length == BASE:
            a.plot(
                c["lambda_nm"], c["il_db"], "o-", color=BLUE, ms=4, label="前向两基模"
            )
            a.plot(c["lambda_nm"], flux_il, "s-", color=TEAL, ms=4, label="截面净通量")
            a.scatter(
                [P["wavelength_nm"]],
                [TARGET["il_db"][0]],
                color=INK,
                marker="D",
                zorder=4,
                label="文献设计点",
            )
        b.plot(
            c["lambda_nm"],
            lr,
            color=color,
            marker=marker,
            ms=4,
            label=f"{length / 1000:g} μm",
        )
        for sample, loss, alt in zip(c, lr, flux_il, strict=True):
            rows.append(
                {
                    "length_nm": length,
                    "input": "TE",
                    "lambda_nm": sample["lambda_nm"],
                    "guided_il_db": sample["il_db"],
                    "flux_il_db": alt,
                    "guided_lr_db": loss,
                }
            )
    write_csv("power_budget", rows)
    a.set(title="(a)  基准长度下的两种收集方式", ylabel="功率比换算损耗 (dB)")
    b.set(title="(b)  长度改变后的反射损耗", ylabel=r"$L_R$ (dB)")
    a.legend(loc="lower center", bbox_to_anchor=(0.22, 0.31), ncol=1)
    b.set_ylim(0, 0.021)
    b.legend(loc="upper center", ncol=2)
    for ax in (a, b):
        ax.set_xlabel("波长 (nm)")
        ax.grid()
    export(fig, "fdtd-power")


def check_reprojection(d, ref, p):
    np.testing.assert_allclose(d["lambda_nm"], ref["lambda_nm"])
    np.testing.assert_allclose(
        d["incident"] * d["net_flux"],
        ref["incident"] * ref["net_flux"],
        atol=1e-7,
    )
    for key in ["target", "residual", "il_db", "er_db"]:
        np.testing.assert_allclose(
            center(d)[key], center(ref)[key], rtol=1e-5, atol=1e-7
        )
    if np.ptp(d["inplaneTE_neff"]) < 1e-3:
        raise ValueError("Expected dispersive mode indices")
    print(
        p,
        "max spectral shift in ER",
        max(abs(d["er_db"] - ref["er_db"])),
        "IL",
        max(abs(d["il_db"] - ref["il_db"])),
    )


def basis_check():
    stats = []
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.55, 3.7), layout="constrained")
    for suffix, color, style, label in [
        ("", BLUE, "-", "固定 1550 nm 模场"),
        ("_spectral", ORANGE, "--", "逐波长模场"),
    ]:
        pair = [load(BASE, pol, suffix=suffix) for pol in POLS]
        wl = pair[0]["lambda_nm"]
        if suffix:
            for d, p in zip(pair, POLS, strict=True):
                ref = load(BASE, p)
                check_reprojection(d, ref, p)
        stats.append({"basis": suffix or "fixed", **summarize(pair)})
        print(stats[-1])
        a.plot(
            wl, np.minimum(*[d["er_db"] for d in pair]), style, color=color, label=label
        )
        b.plot(
            wl, np.maximum(*[d["il_db"] for d in pair]), style, color=color, label=label
        )
    write_csv("basis_comparison", stats)
    a.axhline(TARGET["er_threshold_db"], ls=":", color=INK)
    a.set_title("(a)  两方向较低的消光比")
    b.set_title("(b)  两方向较高的插入损耗")
    for ax, y in [(a, "ER (dB)"), (b, "IL (dB)")]:
        ax.grid()
        ax.axvspan(*TARGET["c_band_nm"], color=TEAL, alpha=0.10)
        ax.set(xlabel="波长 (nm)", ylabel=y, xlim=(wl[0], wl[-1]))
        ax.legend(loc="lower center" if ax == a else "upper right")
    export(fig, "fdtd-basis")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", type=Path, default=API)
    parser.add_argument(
        "tasks",
        nargs="+",
        choices=["compare", "short", "fine", "basis", "mesh", "power"],
    )
    args = parser.parse_args()
    for task in args.tasks:
        if task == "mesh":
            with start("FDTD", args.api) as app:
                audit_mesh(app)
        elif task == "power":
            power_budget()
        elif task == "compare":
            comparison()
        elif task == "basis":
            basis_check()
        elif task == "short":
            write_csv(
                "planes_short", [row for p in POLS for row in probes(SHORT, p, COARSE)]
            )
            fields(SHORT, "TE", COARSE)
        elif task == "fine":
            mesh_check()
            write_csv(
                "planes_fine", [row for pol in POLS for row in probes(BASE, pol, FINE)]
            )
            for pol in POLS:
                fields(BASE, pol, FINE)
