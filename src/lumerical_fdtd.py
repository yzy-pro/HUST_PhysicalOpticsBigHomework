"""3D CPU check of input/output mode powers, first on a four-wire control."""

import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np

from lum_geometry import API, CONFIG, NM, ROOT, P, mesh, start, wires

OUT = ROOT / "results/fdtd"
V = CONFIG["plan"]["validation"]


def build(a, pol, length, step, dz, control, diagnostics=False):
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
    near, ref, far = V["probe_offsets_nm"]
    inset = V["field_inset_nm"]
    planes = {"inplane": -length / 2 - ref, "outplane": length / 2 + ref}
    if diagnostics:
        planes.update(near=length / 2 + near, far=length / 2 + far)
        for label, z in [
            ("entry", -length / 2 + inset),
            ("mid", 0),
            ("exit", length / 2 - inset),
        ]:
            a.addpower(name=label, monitor_type="2D Z-normal", z=z * NM, **port)
            a.set("override global monitor settings", True)
            a.set("frequency points", 1)
    for location, offset in planes.items():
        z = offset * NM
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


def shoulders(length, corner):
    """The length includes both steps; their inner x/y edges keep both slots fixed."""
    t = CONFIG["plan"]["transition"]["shoulder_nm"]
    side = P["wire_side_nm"]
    gap = P["vertical_slot_thickness_nm"]
    if length <= 2 * t or not 0 < corner < side:
        raise ValueError("Invalid intermediate square or central length")
    for sign, label in [(-1, "in"), (1, "out")]:
        yield {
            "name": "shoulder_" + label,
            "index": P["n_si"],
            "x": (gap + corner) / 2 * NM,
            "y": (side + gap + corner / 2) * NM,
            "x_span": corner * NM,
            "y_span": corner * NM,
            "z": sign * (length - t) / 2 * NM,
            "z_span": t * NM,
        }


def transition_name(length, pol, step, dz, corner):
    t = CONFIG["plan"]["transition"]["shoulder_nm"]
    return f"device_{length}_{pol}_d{step}_z{dz}_a{corner}_t{t}"


def run(a, args):
    length = args.length
    name = f"{'straight' if args.control else 'device'}_{length}_{args.pol}_d{args.step}_z{args.dz}"
    if args.corner:
        name = transition_name(length, args.pol, args.step, args.dz, args.corner)
    if args.diagnostics:
        name += "_diag"
    project = OUT / (name + ".fsp")
    if not args.read:
        build(a, args.pol, length, args.step, args.dz, args.control, args.diagnostics)
        if args.corner:
            for block in shoulders(length, args.corner):
                a.addrect(**block)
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
    if args.corner:
        for block in shoulders(length, args.corner):
            for key in ["x", "y", "z", "x_span", "y_span", "z_span"]:
                value = a.getnamed(block["name"], key.replace("_", " "))
                np.testing.assert_allclose(value, block[key], rtol=0, atol=1e-15)
    status = int(a.getresult("FDTD", "status"))
    if status not in [1, 2]:
        raise RuntimeError(f"Failed solver status: {status}")
    if args.reproject:
        export_plane(a, args.pol, "outplane", name + "_spectral", status, spectral=True)
        return
    for output in ["outplane", "near", "far"] if args.diagnostics else ["outplane"]:
        suffix = "" if output == "outplane" else "_" + output
        export_plane(a, args.pol, output, name + suffix, status)
    if args.diagnostics:
        save_fields(a, name)


def save_fields(a, name):
    data = {}
    for label in ["entry", "mid", "exit"]:
        for key in ["x", "y", "z", "f", "Ex", "Ey"]:
            data[f"{label}_{key}"] = np.asarray(a.getdata(label, key)).squeeze()
    np.savez_compressed(OUT / (name + ".npz"), **data)


def export_plane(a, pol, output, name, status, spectral=False):
    results = {}
    fractions = {}
    for channel in ["inplaneTE", "inplaneTM", "outplaneTE", "outplaneTM"]:
        mon = channel.replace("outplane", output)
        label = "TE polarization fraction"
        if spectral:
            # Recompute the expansion basis in memory; never save over the .fsp.
            n = int(np.size(a.getdata("outplane", "f")))
            a.setnamed(mon, "frequency points", n)
            print(name, mon, n, "profiles", flush=True)
        profile = a.getresult(mon, label)
        fraction = np.asarray(profile[label]).ravel()
        if (mon.endswith("TE") and not np.all(fraction > 0.9)) or (
            mon.endswith("TM") and not np.all(fraction < 0.1)
        ):
            raise ValueError(f"Ambiguous port basis: {mon}: {fraction}")
        raw = a.getresult(mon, "expansion for field")
        if spectral:
            # Lumerical can report profiles in reverse spectral order.
            idx = np.argsort(profile["lambda"].ravel())
            np.testing.assert_allclose(
                profile["lambda"].ravel()[idx], raw["lambda"].ravel(), rtol=1e-8, atol=0
            )
            neff = a.getresult(mon, "neff")
            ni = np.argsort(neff["lambda"].ravel())
            np.testing.assert_allclose(
                neff["lambda"].ravel()[ni], raw["lambda"].ravel(), rtol=1e-8, atol=0
            )
            fractions[mon + "_neff"] = neff["neff"].real.ravel()[ni]
            fractions[mon + "_TE_fraction"] = fraction[idx]
        else:
            fractions[mon + "_TE_fraction"] = np.full(
                np.size(raw["lambda"]), fraction.item()
            )
        results[channel] = {
            k: raw[k].ravel() for k in ["lambda", "T_forward", "T_backward", "T_total"]
        }
    rows = metrics(results, pol)
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], *fractions, "status"])
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow(
                dict(**row, **{k: v[i] for k, v in fractions.items()}, status=status)
            )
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
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Add output planes at 300/1500 nm and three internal field snapshots",
    )
    parser.add_argument(
        "--corner",
        type=int,
        default=0,
        help="Intermediate square side in nm, included in total --length; 0 for abrupt junction",
    )
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--read", action="store_true")
    parser.add_argument(
        "--reproject",
        action="store_true",
        help="Postprocess existing standard planes with a mode basis for each DFT sample",
    )
    parser.add_argument("--length", type=int, default=P["rotation_length_nm"])
    parser.add_argument("--pol", choices=["TE", "TM"], default="TE")
    parser.add_argument("--step", type=int, default=V["coarse_xy_nm"])
    parser.add_argument("--dz", type=int, default=V["dz_nm"])
    args = parser.parse_args()
    if args.corner and (args.control or args.diagnostics):
        parser.error("The step variant uses only the primary reference planes")
    if args.diagnostics and (args.control or args.length <= 2 * V["field_inset_nm"]):
        parser.error("Diagnostics require a rotation segment longer than two insets")
    if args.reproject:
        args.read = True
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
