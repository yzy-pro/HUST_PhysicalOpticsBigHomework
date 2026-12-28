"""Run or resume the independent 3D CPU or GPU checks. No solver is needed for archive checks."""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from checks import BAND, POLS, require, verify
from geometry import BASE, ERRORS, device
from sections import GRID, NM, start

# isort: split
import lumerical_fdtd as fd
from lum_geometry import API, P

OUTPUT = BASE / "runs" / "joint"
SPECTRUM = np.arange(1525, 1576)
DZ = 20
SETTINGS = {
    "grid": GRID,
    "dz": DZ,
    "source_nm": [1400, 1700],
    "monitor_nm": [1525, 1575, 1],
    "port_basis_nm": 1550,
    "ref_nm": 900,
    "source_offset_nm": 1650,
    "stop_fs": 650,
    "shutoff": 1e-6,
    "silicon": P["n_si"],
    "silica": P["n_sio2"],
    "boundary": "PML",
}


def grid_span(error):
    return 600 if error[1] >= 70 else GRID


def configure(app, design, error, pol, xy):
    app.newproject()
    fd.build(app, pol, design.length, xy, DZ, False)
    for axis in "xy":
        app.setnamed("core_grid", axis + " span", grid_span(error) * NM)
    # Leave the original broadband pulse and single mode expansion basis in place.
    app.setglobalmonitor("use source limits", False)
    app.setglobalmonitor("minimum wavelength", float(SPECTRUM[0]) * NM)
    app.setglobalmonitor("maximum wavelength", float(SPECTRUM[-1]) * NM)
    app.setglobalmonitor("frequency points", len(SPECTRUM))
    for name, bounds in design.boxes(error).items():
        if name not in ("wire1", "wire2", "wire3", "wire4_in", "wire4_out"):
            app.addrect(name=name, index=P["n_si"])
        for i, axis in enumerate("xyz"):
            lo, hi = bounds[2 * i : 2 * i + 2]
            app.setnamed(name, axis + " span", (hi - lo) * NM)
            app.setnamed(name, axis, (hi + lo) * NM / 2)
    check_layout(app, design, error, pol, xy)


def check_layout(app, design, error, pol, xy):
    for axis in "xy":
        np.testing.assert_allclose(app.getnamed("core_grid",axis+" span")/NM,grid_span(error))
    for name, bounds in design.boxes(error).items():
        actual = [
            app.getnamed(name, f"{axis} {face}") / NM
            for axis in "xyz"
            for face in ("min", "max")
        ]
        np.testing.assert_allclose(actual, bounds, rtol=0, atol=1e-5, err_msg=name)
        np.testing.assert_allclose(float(app.getnamed(name, "index")), P["n_si"])
    require(pol in app.getnamed("input", "mode selection"), "incorrect injection")
    for axis, delta in zip("xyz", [xy, xy, DZ], strict=True):
        np.testing.assert_allclose(app.getnamed("core_grid", "d" + axis) / NM, delta)
        for face in ("min", "max"):
            require(app.getnamed("FDTD", f"{axis} {face} bc") == "PML", "boundary")
    for end, sign in [("in", -1), ("out", 1)]:
        np.testing.assert_allclose(
            app.getnamed(end + "plane", "z") / NM, sign * (design.length / 2 + 900)
        )
        require(
            app.getnamed(end + "plane", "frequency points") == len(SPECTRUM),
            "monitor sampling",
        )
        for basis in POLS:
            require(
                app.getnamed(end + "plane" + basis, "frequency points") == 1,
                "mode basis",
            )
    np.testing.assert_allclose(
        app.getnamed("input", "z") / NM, -design.length / 2 - 1650
    )
    np.testing.assert_allclose(
        float(app.getnamed("FDTD", "background index")), P["n_sio2"]
    )
    np.testing.assert_allclose(
        app.getnamed("FDTD", "simulation time") * 1e15, SETTINGS["stop_fs"]
    )
    np.testing.assert_allclose(
        app.getnamed("FDTD", "auto shutoff min"), SETTINGS["shutoff"]
    )


def mesh(app, design):
    meta = {}
    for axis in "xyz":
        grid = app.getresult("FDTD", axis).ravel() / NM
        meta[axis + "_cells"] = len(grid) - 1
        meta["min_d" + axis] = float(np.min(np.diff(grid)))
    edges = np.array(list(design.edges()))
    meta["edge_error_nm"] = float(
        np.min(np.abs(grid[:, None] - np.r_[-edges, edges]), axis=0).max()
    )
    for end in ["in", "out"]:
        offset = abs(float(app.getdata(end + "plane", "z"))) / NM - design.length / 2
        meta[end + "_offset"] = offset
        for basis in POLS:
            profile = app.getresult(end + "plane" + basis, "TE polarization fraction")
            np.testing.assert_allclose(profile["lambda"] / NM, 1550, rtol=0, atol=1e-5)
    return meta


def job(key, case, xy, pol):
    require(pol in POLS and xy in (15, 12, 10) and case in ERRORS, "job argument")
    d = device(key)
    error = ERRORS[case]
    if key == "W":
        h, gx, gy = error
        error = (h, gx+30, gy+30)
        require(min(d.widths)>=90 and min(error[1:])>=80, "wide gap rule")
    return {
        "design": key,
        "case": case,
        "xy": xy,
        "pol": pol,
        "geometry": d.as_json(),
        "error": list(error),
        "settings": dict(SETTINGS, grid=grid_span(error)),
    }


def label(spec):
    return "{design}_{case}_d{xy}_{pol}".format(**spec)


def check_metadata(meta, spec):
    require(meta["spec"] == spec and meta["status"] == 2, "configuration mismatch")
    require(meta["edge_error_nm"] < 1e-5, "axial interface mismatch")
    for axis in "xy":
        require(
            0.94 * spec["xy"] < meta["min_d" + axis] <= spec["xy"] + 1e-5,
            "transverse grid",
        )
    np.testing.assert_allclose(
        [meta["min_dz"], meta["in_offset"], meta["out_offset"]],
        [DZ, 900, 900],
        atol=1e-5,
        rtol=0,
    )


def run(app, spec, dry, engine, gpu=False):
    name = label(spec)
    d = device(spec["design"])
    args = (d, tuple(spec["error"]), spec["pol"], spec["xy"])
    print(time.ctime(), "start", name, flush=True)
    fsp = OUTPUT / (name + ".fsp")
    log = OUTPUT / (name + "_p0.log")
    done = OUTPUT / (name + ".json")
    cfg = OUTPUT / (name + ".request.json")
    if dry:
        configure(app, *args)
        print("layout verified", name, flush=True)
        return
    if done.exists():
        meta = json.loads(done.read_text())
        check_metadata(meta, spec)
        require(meta.get("backend", "CPU") == ("GPU" if gpu else "CPU"), "backend mismatch")
        verify(pd.read_csv(OUTPUT / (name + ".csv")), SPECTRUM)
        print("verified existing", name, flush=True)
        return
    require(shutil.disk_usage(OUTPUT).free > 3e9, "disk space")
    if cfg.exists():
        require(
            json.loads(cfg.read_text()) == spec, "existing job has different geometry"
        )
    else:
        require(not fsp.exists() and not log.exists(), "unidentified project")
        cfg.write_text(json.dumps(spec, indent=2))
    if not (
        log.exists()
        and b"Simulation completed successfully" in log.read_bytes()
        and fsp.exists()
    ):
        configure(app, *args)
        app.save(str(fsp))
        subprocess.run(
            [str(engine), *(["-gpu"] if gpu else ["-t", "4"]), str(fsp)],
            cwd=OUTPUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=10800,
            check=True,
        )
    app.load(str(fsp))
    check_layout(app, *args)
    require(b"Simulation completed successfully" in log.read_bytes(), "incomplete job")
    require((b"Detected GPU" in log.read_bytes()) == gpu, "solver backend mismatch")
    status = int(app.getresult("FDTD", "status"))
    meta = dict(spec=spec, version=app.version(), status=status, **mesh(app, d))
    if gpu:
        require(b"NVIDIA GeForce RTX 4060" in log.read_bytes(), "GPU not verified")
        meta["backend"] = "GPU"
    check_metadata(meta, spec)
    fd.OUT = OUTPUT
    fd.export_plane(app, spec["pol"], "outplane", name, status)
    band = verify(pd.read_csv(OUTPUT / (name + ".csv")), SPECTRUM)
    require(len(band) == len(BAND), "spectrum size")
    done.write_text(json.dumps(meta, indent=2))
    print(
        time.ctime(), "verified", name, band.er_db.min(), band.il_db.max(), flush=True
    )
    app.newproject()


def jobs(args):
    for item in args:
        name, case, step, *pol = item.split(":")
        for p in pol or POLS:
            yield job(name, case, int(step), p)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--api", type=Path, default=API, help="Lumerical api/python directory"
    )
    parser.add_argument(
        "--dry", action="store_true", help="create and check layouts in CAD only"
    )
    parser.add_argument("cases", nargs="+", metavar="KEY:CASE:XY[:POL]")
    parser.add_argument("--gpu", action="store_true")
    opts = parser.parse_args(argv)
    requests = list(jobs(opts.cases))
    api = opts.api.resolve()
    if not (api / "lumapi.py").is_file():
        parser.error("Pass the directory containing lumapi.py with --api")
    engine = api.parent.parent / "bin" / "fdtd-engine.exe"
    if not opts.dry and not engine.is_file():
        parser.error(f"FDTD engine not found: {engine}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with start("FDTD", api) as a:
        for request in requests:
            run(a, request, opts.dry, engine, **({"gpu": True} if opts.gpu else {}))


if __name__ == "__main__":
    main()
