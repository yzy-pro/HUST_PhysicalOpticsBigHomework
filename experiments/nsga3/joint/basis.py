"""Re-project saved FDTD fields onto wavelength-dependent port modes, in memory."""

import argparse

import numpy as np
import pandas as pd

from archive import KEY, KEY_POL, combined, export
from checks import BAND, POLS, require, summarize, verify
from geometry import HERE, device
from propagate import OUTPUT, SPECTRUM, check_layout, fd, jobs, label, start

CACHE = OUTPUT / "spectral"


def project(specs):
    """Read each project without saving. Reject stale spectra if the project changed."""
    export(specs)
    CACHE.mkdir(exist_ok=True)
    fd.OUT = CACHE
    with start("FDTD") as app:
        for spec in specs:
            k = label(spec)
            print(k, flush=True)
            fsp = OUTPUT / (k + ".fsp")
            dest = CACHE / (k + ".csv")
            if dest.exists() and dest.stat().st_mtime_ns > fsp.stat().st_mtime_ns:
                verify(pd.read_csv(dest), SPECTRUM)
                continue
            stamp = fsp.stat().st_mtime_ns
            app.load(str(fsp))
            check_layout(
                app, device(spec["design"]), spec["error"], spec["pol"], spec["xy"]
            )
            status = int(app.getresult("FDTD", "status"))
            require(status == 2, "incomplete simulation")
            # The mode-expansion monitors initially follow the pulse (1400-1700 nm),
            # whereas the two DFT planes store only 1525-1575 nm. Match both limits
            # before asking Lumerical for all profiles. export_plane also checks the
            # full wavelength arrays returned for the mode fractions and indices.
            for plane in ("inplane", "outplane"):
                for pol in POLS:
                    obj = plane + pol
                    app.setnamed(obj, "use source limits", 0)
                    app.setnamed(obj, "frequency points", len(SPECTRUM))
                    app.setnamed(obj, "use wavelength spacing", 1)
                    for prop, wl in [
                        ("minimum wavelength", SPECTRUM[0]),
                        ("maximum wavelength", SPECTRUM[-1]),
                    ]:
                        app.setnamed(obj, prop, float(wl) * 1e-9)
                    np.testing.assert_allclose(
                        [
                            app.getnamed(obj, prop) * 1e9
                            for prop in ("minimum wavelength", "maximum wavelength")
                        ],
                        SPECTRUM[[0, -1]],
                        atol=1e-5,
                        rtol=0,
                    )
            fd.export_plane(app, spec["pol"], "outplane", k, status, spectral=True)
            verify(pd.read_csv(dest), SPECTRUM)
            app.newproject()
            require(fsp.stat().st_mtime_ns == stamp, "project was modified")


def compare(data, fixed):
    """Require power consistency and identical results at the shared 1550 nm basis."""
    keys = [*KEY_POL, "lambda_nm"]
    metrics = ["target", "residual", "er_db", "il_db", "pce"]
    for _, part in data.groupby(KEY_POL):
        verify(part, BAND)
    for pol in POLS:
        n1 = data["inplane" + pol + "_neff"]
        n2 = data["outplane" + pol + "_neff"]
        require(
            np.isfinite(n1).all() and n1.between(1.444, 3.476).all(), "unguided port"
        )
        np.testing.assert_allclose(n1, n2, atol=1e-6, rtol=0)
    pair = data[keys + metrics].merge(
        fixed[keys + metrics], on=keys, validate="1:1", suffixes=("_new", "_fixed")
    )
    require(len(data) == len(pair) > 0, "missing reference")
    for m in metrics:
        pair[m] = pair[m + "_new"] - pair[m + "_fixed"]
        np.testing.assert_allclose(
            pair.loc[pair.lambda_nm == 1550, m], 0, atol=1e-5, rtol=0
        )
    rows = []
    for key, group in pair.groupby(KEY):
        row = dict(zip(KEY, key, strict=True))
        for m in metrics:
            row["max_abs_delta_" + m] = group[m].abs().max()
        before = (group.er_db_fixed > 20) & (group.il_db_fixed <= 0.4)
        after = (group.er_db_new > 20) & (group.il_db_new <= 0.4)
        row["basic_flips"] = sum(before != after)
        row["strict_flips"] = sum(
            (before & (group.pce_fixed >= 0.999)) != (after & (group.pce_new >= 0.999))
        )
        rows.append(row)
    result = summarize(data, KEY, BAND)
    return result.merge(pd.DataFrame(rows), on=KEY, validate="1:1")


def read(specs):
    return pd.concat(
        [
            verify(pd.read_csv(CACHE / (label(spec) + ".csv")), SPECTRUM).assign(
                **{k: spec[k] for k in KEY_POL}
            )
            for spec in specs
        ],
        ignore_index=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project", nargs="+", metavar="KEY:CASE:XY")
    cli.add_argument("--export", nargs="+", metavar="KEY:CASE:XY")
    opts = cli.parse_args()
    if opts.project:
        specs = list(jobs(opts.project))
        project(specs)
        fixed, _ = export(specs)
        print(compare(read(specs), fixed).round(7).to_string(index=False))
    if opts.project and not opts.export:
        return
    csv = HERE / "basis_band.csv"
    summary = HERE / "basis_summary.csv"
    fixed, _ = combined()
    if opts.export:
        data = read(list(jobs(opts.export)))
        stats = compare(data, fixed)
        data.to_csv(csv, index=False)
        stats.to_csv(summary, index=False)
    stats = compare(pd.read_csv(csv), fixed)
    pd.testing.assert_frame_equal(stats, pd.read_csv(summary), atol=1e-9, rtol=1e-8)
    print(stats.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
