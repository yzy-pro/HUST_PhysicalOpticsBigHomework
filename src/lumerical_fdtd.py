"""3D CPU check of input/output mode powers, first on a four-wire control."""

import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np

from lum_geometry import API, NM, ROOT, P, mesh, start, wires

OUT = ROOT / "results/fdtd"


def build(a, pol, length, step, dz, control):
    gap = P["vertical_slot_thickness_nm"]
    assert gap == P["horizontal_slot_thickness_nm"]
    cy = (P["wire_side_nm"] + gap / 2) * NM
    depth = length + 4800
    # Translate the longitudinal origin to the device midpoint.
    for w in wires(gap):
        if control or w["name"] != "wire4":
            a.addrect(**w, z=0.0, z_span=(depth + 4000) * NM)
        else:
            for sign in [-1, 1]:
                w["name"] = "wire4_in" if sign < 0 else "wire4_out"
                a.addrect(**w, z=sign * (length / 2 + 2200) * NM, z_span=4400 * NM)
    a.addfdtd(
        dimension="3D",
        background_index=P["n_sio2"],
        x=0.0,
        y=cy,
        z=0.0,
        x_span=3000 * NM,
        y_span=3100 * NM,
        z_span=depth * NM,
        mesh_accuracy=1,
        simulation_time=650e-15,
        auto_shutoff_min=1e-6,
    )
    mesh(a, gap, step, 480, depth + 4000, dz)
    a.setglobalsource("wavelength start", 1400 * NM)
    a.setglobalsource("wavelength stop", 1700 * NM)
    a.setglobalmonitor("use wavelength spacing", True)
    a.setglobalmonitor("frequency points", 61)
    port = {"x": 0.0, "y": cy, "x_span": 2880 * NM, "y_span": 2980 * NM}
    a.addmode(
        name="input",
        injection_axis="z-axis",
        direction="Forward",
        z=-(length / 2 + 1650) * NM,
        **port,
        mode_selection=f"fundamental {pol} mode",
    )
    for location, sgn in [("inplane", -1), ("outplane", 1)]:
        z = sgn * (length / 2 + 900) * NM
        a.addpower(name=location, monitor_type="2D Z-normal", z=z, **port)
        for basis in ["TE", "TM"]:
            a.addmodeexpansion(
                name=location + basis,
                monitor_type="2D Z-normal",
                z=z,
                **port,
                mode_selection=f"fundamental {basis} mode",
            )
            a.setexpansion("field", location)


def run(a, args):
    length = args.length
    name = f"{'straight' if args.control else 'device'}_{length}_{args.pol}_d{args.step}_z{args.dz}"
    project = OUT / (name + ".fsp")
    if not args.read:
        build(a, args.pol, length, args.step, args.dz, args.control)
        a.save(str(project))
        engine = args.api.parents[1] / "bin/fdtd-engine.exe"
        print("Running", name, flush=True)
        subprocess.run(
            [str(engine), "-t", str(args.threads), str(project)],
            cwd=OUT,
            timeout=1800,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    a.load(str(project))
    status = int(a.getresult("FDTD", "status"))
    if status not in [1, 2]:
        raise RuntimeError(f"Failed solver status: {status}")
    results = {}
    fractions = {}
    for mon in ["inplaneTE", "inplaneTM", "outplaneTE", "outplaneTM"]:
        label = "TE polarization fraction"
        fraction = a.getresult(mon, label)[label].item()
        if (mon.endswith("TE") and not fraction > 0.9) or (
            mon.endswith("TM") and not fraction < 0.1
        ):
            raise ValueError(f"Ambiguous port basis: {mon}: {fraction}")
        fractions[mon + "_TE_fraction"] = fraction
        raw = a.getresult(mon, "expansion for field")
        results[mon] = {
            k: raw[k].ravel() for k in ["lambda", "T_forward", "T_backward", "T_total"]
        }
    rows = metrics(results, args.pol)
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], *fractions, "status"])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(**row, **fractions, status=status))
            if abs(row["lambda_nm"] - P["wavelength_nm"]) < 0.01:
                print(
                    name,
                    {k: round(float(v), 8) for k, v in row.items()},
                    "status",
                    status,
                    flush=True,
                )


def metrics(results, pol):
    """Forward guided-mode normalization, not net input flux. For controls PCE is leakage."""
    cross = "TM" if pol == "TE" else "TE"
    wl = results["inplaneTE"]["lambda"] / NM
    for channel in results.values():
        np.testing.assert_allclose(channel["lambda"] / NM, wl, rtol=1e-9)

    def power(plane, basis, direction="forward"):
        return results[plane + "plane" + basis]["T_" + direction]

    inc = power("in", pol)
    leak = power("in", cross)
    target = power("out", cross)
    same = power("out", pol)
    back = -power("in", pol, "backward") - power("in", cross, "backward")
    if (
        not np.all(np.isfinite([inc, leak, target, same, back]))
        or np.any(inc <= 0)
        or np.any(target + same <= 0)
        or np.any(np.minimum(target, same) < 0)
    ):
        raise ValueError("Invalid modal power")
    with np.errstate(divide="ignore"):
        data = {
            "lambda_nm": wl,
            "incident": inc,
            "input_leak": leak / inc,
            "reflected": back / inc,
            "target": target / inc,
            "residual": same / inc,
            "net_flux": power("out", pol, "total") / inc,
            "pce": target / (target + same),
            "er_db": 10 * np.log10(target / same),
            "il_db": -10 * np.log10((target + same) / inc),
        }
    return [dict(zip(data, r, strict=True)) for r in zip(*data.values(), strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", type=Path, default=API)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--read", action="store_true")
    parser.add_argument("--length", type=int, default=P["rotation_length_nm"])
    parser.add_argument("--pol", choices=["TE", "TM"], default="TE")
    parser.add_argument("--step", type=int, default=15)
    parser.add_argument("--dz", type=int, default=30)
    args = parser.parse_args()
    if (
        args.length < 0
        or (not args.control and args.length == 0)
        or min(args.step, args.dz, args.threads) <= 0
    ):
        parser.error(
            "Expected positive parameters; length=0 only for a straight control"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    with start("FDTD", args.api) as app:
        run(app, args)


if __name__ == "__main__":
    main()
