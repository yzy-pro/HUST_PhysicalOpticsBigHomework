"""Solve the two hybrid modes and verify saved MODE projects by reloading."""

import argparse
import csv
from pathlib import Path

import numpy as np

from lum_geometry import API, CONFIG, NM, ROOT, P, mesh, start, wires

OUT = ROOT / "results/mode"


def solve(app, gap, step):
    app.newproject()
    for w in list(wires(gap))[:3]:
        app.addrect(**w, z=0.0, z_span=2e-6)
    box = CONFIG["plan"]["yee"]["box_nm"] * NM
    cy = (P["wire_side_nm"] + gap / 2) * NM
    app.addfde(
        solver_type="2D Z normal",
        background_index=P["n_sio2"],
        x=0.0,
        y=cy,
        z=0.0,
        x_span=box,
        y_span=box,
        mesh_cells_x=60,
        mesh_cells_y=60,
    )
    mesh(app, gap, step, 480, 2000)
    app.select("FDE")
    app.setanalysis("wavelength", P["wavelength_nm"] * NM)
    app.setanalysis("number of trial modes", 2)
    if int(app.findmodes()) < 2:
        raise RuntimeError("Missing guided mode")
    path = str(OUT / f"slot{gap}_dx{step}.lms")
    app.save(path)
    app.newproject()
    app.load(path)
    x, y = (app.getdata("mode1", q).ravel() / NM for q in "xy")
    print("grid", len(x), len(y), np.min(np.diff(x)), np.max(np.diff(x)))
    xx, yy = np.meshgrid(x, y, indexing="ij")
    n = np.full(xx.shape, P["n_sio2"])
    for w in list(wires(gap))[:3]:
        mask = (abs(xx - w["x"] / NM) < P["wire_side_nm"] / 2 + 1e-6) & (
            abs(yy - w["y"] / NM) < P["wire_side_nm"] / 2 + 1e-6
        )
        n[mask] = P["n_si"]
    data = {"x": x, "y": y}
    row = {
        "slot_nm": gap,
        "step_nm": step,
        "nx": len(x),
        "ny": len(y),
        "min_dx_nm": np.min(np.diff(x)),
        "min_dy_nm": np.min(np.diff(y)),
    }
    for i in [1, 2]:
        mode = f"mode{i}"
        row[f"n{i}"] = float(np.real(app.getdata(mode, "neff")).item())
        intensities = []
        for q in ["Ex", "Ey"]:
            field = app.getdata(mode, q).squeeze()
            data[f"{q}{i}"] = field
            intensities.append(
                np.trapezoid(np.trapezoid(n * abs(field) ** 2, y, axis=1), x)
            )
        row[f"theta{i}_deg"] = np.degrees(np.arctan2(*intensities))
    if not P["n_sio2"] < row["n2"] < row["n1"] < P["n_si"]:
        raise RuntimeError(row)
    row["half_beat_um"] = P["wavelength_nm"] * 1e-3 / (2 * (row["n1"] - row["n2"]))
    np.savez_compressed(OUT / f"slot{gap}_dx{step}.npz", **data)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", type=Path, default=API)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with start("MODE", args.api) as app:
        rows = []
        for step in CONFIG["plan"]["mode"]["mesh_levels_nm"]:
            for gap in [
                P["vertical_slot_thickness_nm"],
                CONFIG["targets"]["short_slot_nm"],
            ]:
                row = solve(app, gap, step)
                print(row, flush=True)
                rows.append(row)
        with (OUT / "modes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
