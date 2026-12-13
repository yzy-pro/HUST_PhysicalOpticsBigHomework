"""Independent two-mode tolerance sweep around the previously selected design."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

from graphics import CONFIG, INK, TEAL, export, plt
from lum_geometry import API, start
from screen_transition import OPT, OUT, PLAN, WL, T, cache, metrics, transfer

SPEC = CONFIG["plan"]["tolerance"]
SIDE, CORE = SPEC["side_nm"], SPEC["core_nm"]
DA, DL = SPEC["side_offsets_nm"], SPEC["core_offsets_nm"]
SIZES = [SIDE + d for d in DA]
STEPS = PLAN["mode_steps_nm"]


def run(api):
    OUT.mkdir(parents=True, exist_ok=True)
    for step in STEPS:
        with start("MODE", api) as app:
            cache(app, step, sizes=SIZES, stem="tolerance")


def points(step):
    """Use newly solved sections only; never infer missing widths by interpolation."""
    with np.load(OUT / f"tolerance_d{step}.npz") as f:
        records = zip(
            *(f[k] for k in ("wl", "width", "core_n", "n", "a", "b")), strict=True
        )
        for wl, width, core_n, n, a, b in records:
            if width == 0:
                continue
            for dl in DL:
                pce, il = metrics(transfer(wl, core_n, n, a, b, CORE + dl, T))
                for i, pol in enumerate(("TE", "TM")):
                    yield {
                        "da_nm": width - SIDE,
                        "dl_nm": dl,
                        "step_nm": step,
                        "lambda_nm": wl,
                        "pol": pol,
                        "pce": pce[i],
                        "il_db": il[i],
                    }


def assess(eta, loss):
    threshold = 1 / (1 + 10 ** (-CONFIG["targets"]["er_threshold_db"] / 10))
    passed = eta > threshold and loss <= OPT["max_il_db"]
    return passed, passed and eta >= SPEC["strict_pce"]


def aggregate(samples):
    expected = {(step, wl, pol) for step in STEPS for wl in WL for pol in ("TE", "TM")}
    groups = {(da, dl): [] for da in DA for dl in DL}
    for r in samples:
        groups[r["da_nm"], r["dl_nm"]].append(r)
    rows = []
    for (da, dl), group in groups.items():
        keys = {(r["step_nm"], r["lambda_nm"], r["pol"]) for r in group}
        if keys != expected or len(group) != len(expected):
            raise ValueError(f"Missing or duplicate samples at {da}, {dl}")
        row = {
            "da_nm": da,
            "dl_nm": dl,
            "side_nm": SIDE + da,
            "core_nm": CORE + dl,
            "total_nm": CORE + dl + 2 * T,
        }
        for field, op in [("pce", min), ("il_db", max)]:
            worst = op(group, key=lambda r: r[field])
            row[field] = worst[field]
            for key in ["step_nm", "lambda_nm", "pol"]:
                row[field + "_" + key] = worst[key]
        row["pass_basic"], row["pass_strict"] = assess(row["pce"], row["il_db"])
        rows.append(row)
    return rows


def check_nominal(samples):
    for step in STEPS:
        group = [
            r for r in samples if r["step_nm"] == step and r["da_nm"] == r["dl_nm"] == 0
        ]
        with (OUT / f"steps_d{step}.csv").open() as f:
            (ref,) = [
                r
                for r in csv.DictReader(f)
                if int(r["side_nm"]) == SIDE and int(r["core_nm"]) == CORE
            ]
        np.testing.assert_allclose(
            [min(r["pce"] for r in group), max(r["il_db"] for r in group)],
            [float(ref["min_pce"]), float(ref["max_il_db"])],
            rtol=0,
            atol=1e-5,
        )


def phase_check(step, rows):
    """First-order design rule: preserve nominal phase, not necessarily max PCE."""
    with np.load(OUT / f"tolerance_d{step}.npz") as f:
        idx = (f["wl"] == CONFIG["paper"]["wavelength_nm"]) & (f["width"] > 0)
        np.testing.assert_array_equal(f["width"][idx], SIZES)
        dn_s = -np.diff(f["n"][idx], axis=1).ravel()
        dn_c = -np.diff(f["core_n"][idx], axis=1).ravel()
        offdiag = abs(f["b"][idx][:, [0, 1], [1, 0]]) ** 2
    if np.any(dn_s <= 0) or np.any(dn_c <= 0):
        raise ValueError("Check mode order for phase interpretation")
    dl = -2 * T * (dn_s - dn_s[DA.index(0)]) / dn_c
    for i, da in enumerate(DA):
        group = [r for r in rows if r["da_nm"] == da]
        best = max(group, key=lambda r: r["pce"])
        yield {
            "step_nm": step,
            "da_nm": da,
            "delta_n_core": dn_c[i],
            "delta_n_step": dn_s[i],
            "max_cross_power": offdiag[i].max(),
            "phase_match_dl_nm": dl[i],
            "within_scan": min(DL) <= dl[i] <= max(DL),
            "joint_best_sample_dl_nm": best["dl_nm"],
            "joint_best_sample_pce": best["pce"],
        }


def plot(rows):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(9.0, 4.0), layout="constrained", width_ratios=[1.35, 1]
    )
    grid = np.array([100 * r["pce"] for r in rows]).reshape(len(DA), len(DL))
    a.pcolormesh(grid, cmap="YlGnBu_r", edgecolors="white", lw=0.5)
    for (i, j), value in np.ndenumerate(grid):
        r = rows[i * len(DL) + j]
        if r["pass_strict"]:
            a.add_patch(
                Rectangle((j + 0.025, i + 0.025), 0.95, 0.95, fc="none", ec=INK, lw=1.3)
            )
        a.text(
            j + 0.5,
            i + 0.5,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=8.5,
            color=INK if value > grid.min() + 0.40 * np.ptp(grid) else "white",
        )
    a.set(
        xticks=np.arange(len(DL)) + 0.5,
        xticklabels=DL,
        yticks=np.arange(len(DA)) + 0.5,
        yticklabels=DA,
        title="(a)  双输入最低 PCE (%)",
        xlabel=r"中央段长度偏差 $\Delta L_c$ (nm)",
        ylabel=r"台阶边长偏差 $\Delta a$ (nm)",
    )
    upper = [max(r["il_db"] for r in rows if r["da_nm"] == da) for da in DA]
    b.plot(DA, upper, "o-", color=TEAL, ms=5)
    for da, loss in zip(DA, upper, strict=True):
        b.annotate(
            f"{loss:.3f}",
            (da, loss),
            xytext=(-13 if da > 0 and da != DA[-1] else 0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
        )
    b.margins(x=0.12, y=0.16)
    b.grid()
    b.set(
        xticks=DA,
        title="(b)  各边长下七种长度的最大估计插损",
        xlabel=r"台阶边长偏差 $\Delta a$ (nm)",
        ylabel="IL (dB)",
    )
    export(fig, "step-tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", type=Path, default=API)
    parser.add_argument(
        "--read", action="store_true", help="Use the independent MODE tolerance caches"
    )
    args = parser.parse_args()
    if not args.read:
        run(args.api)
    samples = [r for step in STEPS for r in points(step)]
    rows = aggregate(samples)
    check_nominal(samples)
    phase_rows = [r for step in STEPS for r in phase_check(step, rows)]
    for stem, data in [
        ("tolerance_samples", samples),
        ("tolerance_joint", rows),
        ("tolerance_phase", phase_rows),
    ]:
        with (OUT / (stem + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    for field in ("pass_basic", "pass_strict"):
        print(field, sum(r[field] for r in rows), "/", len(rows))
    print(min(rows, key=lambda r: r["pce"]))
    print(max(rows, key=lambda r: r["il_db"]))
    plot(rows)
