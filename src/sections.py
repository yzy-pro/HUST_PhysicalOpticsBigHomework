"""Run the independent section study. Never uses target ER, IL or length in solve()."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import csv
import tomllib
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from yee import solve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "yee"


def overlap(a, b):
    """Normalized transverse-field correlation, a branch diagnostic, not power."""

    def centers(x):
        return (x[1:] + x[:-1]) / 2

    interp = RegularGridInterpolator(
        (centers(a.y), centers(a.x)),
        a.fields.transpose(2, 3, 0, 1),
        bounds_error=False,
        fill_value=0.0,
    )
    ref = interp((centers(b.y)[:, None], centers(b.x)[None, :]))
    weight = np.sqrt(np.outer(np.diff(b.y), np.diff(b.x)))

    def normalize(fields):
        flat = (fields * weight).reshape(2, -1)
        return flat / np.linalg.norm(flat, axis=1, keepdims=True)

    return abs(normalize(ref.transpose(2, 3, 0, 1)) @ normalize(b.fields).T)


def export(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(sol):
    theta, amp = sol.angles()
    return {
        "n1": sol.neff[0],
        "n2": sol.neff[1],
        "half_beat_um": sol.half_beat_um,
        "theta1_deg": theta[0],
        "theta2_deg": theta[1],
        "amp1_deg": amp[0],
        "amp2_deg": amp[1],
        "max_residual": max(sol.residual),
    }


def cross_checks(p, m, y, short_slot):
    """Refine selected off-axis and narrow-slot cases, also check spectral shift."""
    rows = []
    side, grids = p["wire_side_nm"], m["mesh_levels_nm"]
    wide, coarse = max(m["fig4_wire_side_nm"]), [y["sweep_step_nm"]]
    for w, ts, h, levels in [
        (side, short_slot, side, grids),
        (side, 40, 160, grids),
        (side, 40, 200, grids),
        (wide, 80, wide, coarse),
        (wide, 20, wide, coarse),
    ]:
        for step in levels:
            shift = p["n_si"] + 0.01 if w == wide else y["shift_index"]
            sol = solve(
                p, step, y["box_nm"], w=w, ts1=ts, ts2=ts, h1=h, shift_index=shift
            )
            rows.append(
                dict(
                    w_nm=w,
                    ts_nm=ts,
                    h1_nm=h,
                    step_nm=step,
                    shift_index=shift,
                    **summary(sol),
                )
            )
            print(f"w={w}, ts={ts}, h1={h}, grid={step}: {sol.half_beat_um:.5f} um")
    export("checks", rows)


def run(sweep, checks):
    cfg = tomllib.loads((ROOT / "configs/wang2015.toml").read_text(encoding="utf8"))
    p, plan = cfg["paper"], cfg["plan"]
    m, y = plan["mode"], plan["yee"]
    step, box = y["sweep_step_nm"], y["box_nm"]
    OUT.mkdir(parents=True, exist_ok=True)

    if checks:
        cross_checks(p, m, y, cfg["targets"]["short_slot_nm"])
        if not sweep:
            return

    def compute(grid=step, window=box, **dims):
        return solve(p, grid, window, shift_index=y["shift_index"], **dims)

    rows = []
    for grid, window in [(h, box) for h in m["mesh_levels_nm"]] + [
        (y["check_step_nm"], y["check_box_nm"])
    ]:
        sol = compute(grid, window)
        print(
            f"grid {grid}, window {window}: {sol.neff}, Lpi={sol.half_beat_um:.5f} um"
        )
        rows.append(dict(step_nm=grid, box_nm=window, **summary(sol)))
        if grid == min(m["mesh_levels_nm"]) and window == box:
            np.savez_compressed(OUT / "fields.npz", **asdict(sol))
    export("convergence", rows)
    if not sweep:
        return

    # Fig. 3a and 3b share one series; solve it only once.
    series = [(s, s) for s in m["fig3_equal_slots_nm"]]
    series += [(m["fig3b_ts1_nm"], t) for t in m["fig3b_ts2_nm"]]
    angles = []
    for s, t in dict.fromkeys(series):
        prev = None
        for h in m["fig3_h1_nm"]:
            sol = compute(h1=h, ts1=s, ts2=t)
            corr = np.eye(2) if prev is None else overlap(prev, sol)
            angles.append(
                dict(
                    ts1_nm=s,
                    ts2_nm=t,
                    h1_nm=h,
                    same_corr=corr.trace() / 2,
                    swap_corr=corr[::-1].trace() / 2,
                    **summary(sol),
                )
            )
            prev = sol
        print(f"Fig. 3: ts1={s}, ts2={t} nm", flush=True)
    export("fig3", angles)
    lengths = []
    for w in m["fig4_wire_side_nm"]:
        for t in m["fig4_equal_slots_nm"]:
            sol = compute(w=w, ts1=t, ts2=t)
            lengths.append(dict(w_nm=w, ts_nm=t, **summary(sol)))
        print(f"Fig. 4: w={w} nm", flush=True)
    export("fig4", lengths)
    export(
        "angle_study",
        [
            dict(h1_nm=h, **summary(compute(h1=h)))
            for h in plan["fdtd"]["angle_study_h1_nm"]
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep", action="store_true", help="Also compute Figs. 3/4 and h1 study"
    )
    parser.add_argument("--checks", action="store_true", help="Refine reference cases")
    args = parser.parse_args()
    run(args.sweep, args.checks)
