"""Geometry-dependent two-mode estimate using power-normalized MODE projections."""

import argparse
import csv
from pathlib import Path

import numpy as np

from lum_geometry import API, CONFIG, NM, P, mesh, start, wires
from lumerical_mode import OUT


def inner(a, b, area):
    """Symmetrized +z power pairing, conjugate-linear in a."""
    ax, ay, hx, hy = a.conj()
    bx, by, gx, gy = b
    return np.sum((ax * gy - ay * gx + bx * hy - by * hx) * area) / 4


def normalized(field, area):
    power = inner(field, field, area).real
    if not power > 0:
        raise ValueError("Non-forward mode")
    return field / np.sqrt(power)


def extract(a):
    a.select("FDE")
    if int(a.findmodes()) < 2:
        raise ValueError("Missing guided mode")
    grid = [a.getdata("mode1", q).ravel() for q in "xy"]
    area = np.outer(*[np.gradient(v) for v in grid])
    fields = []
    indices = []
    fractions = []
    for mode in ["mode1", "mode2"]:
        field = np.stack(
            [a.getdata(mode, q).squeeze() for q in ("Ex", "Ey", "Hx", "Hy")]
        )
        fields.append(normalized(field, area))
        indices.append(np.real(a.getdata(mode, "neff")).item())
        fractions.append(float(a.getdata(mode, "TE polarization fraction")))
    if abs(inner(*fields, area)) > 0.01 or min(indices) <= P["n_sio2"]:
        raise ValueError("Check orthogonality or guidance")
    return np.array(indices), np.array(fractions), fields, grid, area


def setup_fde(a, step):
    gap = P["vertical_slot_thickness_nm"]
    cy = (P["wire_side_nm"] + gap / 2) * NM
    for w in wires(gap):
        a.addrect(**w, z=0.0, z_span=2e-6)
    a.addfde(
        solver_type="2D Z normal",
        background_index=P["n_sio2"],
        x=0.0,
        y=cy,
        z=0.0,
        x_span=3000 * NM,
        y_span=3100 * NM,
        mesh_cells_x=60,
        mesh_cells_y=60,
    )
    mesh(a, gap, step, 480, 2000)
    a.select("FDE")
    a.setanalysis("wavelength", P["wavelength_nm"] * NM)
    a.setanalysis("number of trial modes", 2)


def study(a, step):
    setup_fde(a, step)
    gap = P["vertical_slot_thickness_nm"]
    _, te, ports, grid, area = extract(a)
    if max(te) < 0.90 or min(te) > 0.10:
        raise ValueError(f"Ambiguous TE/TM: {te}")
    ports = [ports[np.argmax(te)], ports[np.argmin(te)]]
    a.switchtolayout()
    a.setnamed("wire4", "enabled", 0)
    rows = []
    for h in CONFIG["plan"]["fdtd"]["angle_study_h1_nm"]:
        a.setnamed("wire1", "y max", (P["wire_side_nm"] + gap + h) * NM)
        ns, _, modes, axes, _ = extract(a)
        for x, y in zip(grid, axes, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-15, rtol=0)
        if not ns[0] > ns[1]:
            raise ValueError("Expected descending mode indices")
        c = np.array([[inner(m, p, area) for p in ports] for m in modes])
        phase = 2 * np.pi * P["rotation_length_nm"] * (ns - ns[1]) / P["wavelength_nm"]
        transfer = c.conj().T @ np.diag(np.exp(-1j * phase)) @ c
        power = abs(transfer) ** 2
        alpha = np.degrees(np.arctan2(abs(c[1, 0]), abs(c[0, 0])))
        row = {
            "h1_nm": h,
            "step_nm": step,
            "alpha_deg": alpha,
            "n1": ns[0],
            "n2": ns[1],
            "te_port_fraction": max(te),
            "tm_port_fraction": min(te),
            "te_weight1": abs(c[0, 0]) ** 2,
            "te_weight2": abs(c[1, 0]) ** 2,
            "te_pce": power[1, 0] / sum(power[:, 0]),
            "tm_pce": power[0, 1] / sum(power[:, 1]),
        }
        print(h, alpha, row["te_pce"], row["tm_pce"], flush=True)
        rows.append(row)
        a.switchtolayout()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", type=Path, default=API)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with start("MODE", args.api) as app:
        rows = study(app, CONFIG["plan"]["yee"]["check_step_nm"])
    with (OUT / "projection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
