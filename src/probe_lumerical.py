"""Check Lumerical CAD communication and optionally run a tiny local solver test."""

import argparse
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

LICENSE_VAR = "ANSYSLMD_LICENSE_FILE"


def prepare_license():
    """Restore only a missing Windows variable, never write user/machine settings."""
    if os.environ.get(LICENSE_VAR):
        return "process"
    if sys.platform == "win32":
        import winreg

        for label, root, path in [
            ("user", winreg.HKEY_CURRENT_USER, "Environment"),
            (
                "machine",
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ),
        ]:
            try:
                with winreg.OpenKey(root, path) as key:
                    value, kind = winreg.QueryValueEx(key, LICENSE_VAR)
            except (FileNotFoundError, PermissionError):
                continue
            if kind == winreg.REG_EXPAND_SZ:
                value = winreg.ExpandEnvironmentStrings(value)
            if isinstance(value, str) and value.strip():
                os.environ[LICENSE_VAR] = value
                return label
    return "unset (use Ansys defaults)"


def smoke_mode(app):
    # A single rectangular test guide, unrelated to the cross-slot study.
    app.eval("""
        addrect; set("index",3.476); set("x span",500e-9); set("y span",220e-9);
        addfde; set("solver type","2D Z normal"); set("background index",1.444);
        set("x span",3e-6); set("y span",3e-6);
        set("mesh cells x",100); set("mesh cells y",100);
        setanalysis("wavelength",1.55e-6); setanalysis("number of trial modes",2);
        count=findmodes; index1=real(getdata("mode1","neff"));
    """)
    n = float(app.getv("index1"))
    if not 1.444 < n < 3.476:
        raise RuntimeError(f"Unexpected test guide effective index: {n}")
    print(f"MODE FDE passed: {int(app.getv('count'))} modes, test guide n_eff={n:.6f}")


def smoke_fdtd(app, engine, directory):
    # Keep both the simulation and logs out of the workspace. Run a single CPU thread.
    app.eval("""
        addfdtd; set("dimension","3D"); set("mesh accuracy",1);
        set("x span",2e-6); set("y span",2e-6); set("z span",2e-6);
        set("simulation time",150e-15);
        adddipole; set("wavelength start",1.4e-6); set("wavelength stop",1.7e-6);
        addtime; set("name","probe"); set("monitor type","Point"); set("x",0.4e-6);
    """)
    project = directory / "test.fsp"
    app.save(str(project))
    subprocess.run(
        [str(engine), "-t", "1", str(project)],
        cwd=directory,
        timeout=90,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    app.load(str(project))
    app.eval("""
        peak=max(abs(getdata("probe","Ex")))+max(abs(getdata("probe","Ey")))+max(abs(getdata("probe","Ez")));
        samples=length(getdata("probe","t"));
    """)
    peak, samples = float(app.getv("peak")), int(app.getv("samples"))
    if not math.isfinite(peak) or peak <= 0 or samples < 2:
        raise RuntimeError("Expected a nonzero field time trace")
    print(f"FDTD 3D CPU passed: {samples} time samples, nonzero field")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=("MODE", "FDTD"))
    parser.add_argument(
        "--solve", action="store_true", help="Run a small local test after opening CAD"
    )
    parser.add_argument(
        "--api",
        type=Path,
        default=Path(r"D:\Program Files\ANSYS Inc\v251\Lumerical\api\python"),
    )
    args = parser.parse_args()
    api = args.api.resolve()
    if not (api / "lumapi.py").is_file():
        parser.error("Pass the directory containing lumapi.py with --api")
    print(f"{LICENSE_VAR} source: {prepare_license()}", flush=True)
    sys.path.insert(0, str(api))
    import lumapi

    try:
        with (
            tempfile.TemporaryDirectory(prefix="lum-probe-") as tmp,
            getattr(lumapi, args.product)(hide=True) as app,
        ):
            app.eval("check_value=1+1;")
            if app.getv("check_value") != 2:
                raise RuntimeError("Unexpected Lumerical script result")
            print(f"{args.product} CAD API passed.", flush=True)
            if args.solve and args.product == "MODE":
                smoke_mode(app)
            elif args.solve:
                smoke_fdtd(app, api.parents[1] / "bin" / "fdtd-engine.exe", Path(tmp))
    except lumapi.LumApiError as error:
        raise SystemExit(f"{args.product} API: {error}") from error


if __name__ == "__main__":
    main()
