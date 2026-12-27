"""Recheck S130 and the pre-existing S135, keeping legacy 15 x 15 x 30 nm settings."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from checks import BAND, POLS, require, summarize, verify

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2] / "results" / "fdtd"
CASES = [(130, 19500), (135, 19700)]
KEYS = ["side_nm", "length_nm", "pol"]
WAVES = BAND[::5]


def read_projects():
    sys.path.insert(0, str(HERE.parents[2] / "src"))
    from lum_geometry import NM, start
    from lumerical_fdtd import shoulders, transition_name

    rows = []
    meshes = []
    with start("FDTD") as a:
        for side, length in CASES:
            for pol in POLS:
                name = transition_name(length, pol, 15, 30, side)
                key = {"side_nm": side, "length_nm": length, "pol": pol}
                a.load(str(RAW / (name + ".fsp")))
                require(int(a.getresult("FDTD", "status")) == 2, name)
                log = (RAW / (name + "_p0.log")).read_bytes()
                require(b"Simulation completed successfully" in log, name)
                require(pol in a.getnamed("input", "mode selection"), name)
                meta = dict(**key, version=a.version(), status=2)
                for axis, step in zip("xyz", (15, 15, 30), strict=True):
                    grid = a.getresult("FDTD", axis).ravel() / NM
                    meta[axis + "_cells"] = len(grid) - 1
                    meta["min_d" + axis] = float(np.min(np.diff(grid)))
                    require(abs(meta["min_d" + axis] - step) < 0.1, name)
                for b in shoulders(length, side):
                    for attr in ("x", "y", "z", "x_span", "y_span", "z_span"):
                        np.testing.assert_allclose(
                            a.getnamed(b["name"], attr.replace("_", " ")),
                            b[attr],
                            atol=1e-15,
                            rtol=0,
                        )
                for end, face in (("in", "max"), ("out", "min")):
                    edge = abs(a.getnamed("wire4_" + end, "z " + face)) / NM
                    np.testing.assert_allclose(edge, length / 2, atol=1e-5, rtol=0)
                    meta[end + "_offset"] = (
                        abs(float(a.getdata(end + "plane", "z"))) / NM - edge
                    )
                    require(abs(meta[end + "_offset"] - 900) < 1, "reference plane")
                meshes.append(meta)
                x = verify(pd.read_csv(RAW / (name + ".csv")), np.arange(1400, 1701, 5))
                # Compare the exported powers directly to the saved expansion monitors.
                inc = a.getresult("inplane" + pol, "expansion for field")[
                    "T_forward"
                ].ravel()
                np.testing.assert_allclose(x.incident, inc[x.index], atol=1e-8, rtol=0)
                for basis in POLS:
                    raw = a.getresult("outplane" + basis, "expansion for field")[
                        "T_forward"
                    ].ravel()
                    col = "residual" if basis == pol else "target"
                    np.testing.assert_allclose(
                        x[col], (raw / inc)[x.index], atol=1e-8, rtol=0
                    )
                rows.append(x.assign(**key))
    pd.DataFrame(meshes).to_csv(HERE / "single_mesh.csv", index=False)
    pd.concat(rows, ignore_index=True).to_csv(HERE / "single_band.csv", index=False)


def audit():
    d = pd.read_csv(HERE / "single_band.csv")
    m = pd.read_csv(HERE / "single_mesh.csv")
    expected = {(s, l, p) for s, l in CASES for p in POLS}
    for frame in (d, m):
        require(
            set(frame[KEYS].itertuples(index=False, name=None)) == expected,
            "unexpected design",
        )
    require(len(m) == 4 and m.status.eq(2).all(), "missing mesh audit")
    np.testing.assert_allclose(
        m[["min_dx", "min_dy", "min_dz"]], [[15, 15, 30]] * 4, rtol=0, atol=0.1
    )
    require(
        (m[["in_offset", "out_offset"]] - 900).abs().max().max() < 1, "reference plane"
    )
    for _, x in d.groupby(KEYS):
        verify(x, WAVES)
    summary = summarize(d, KEYS[:2], WAVES)
    paired = d.pivot(
        index=["lambda_nm", "pol"],
        columns="side_nm",
        values=["er_db", "il_db", "target"],
    )
    for metric in ("er_db", "il_db", "target"):
        delta = paired[metric, 130] - paired[metric, 135]
        print(metric, "S130 - S135", delta.min(), delta.max())
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--projects", action="store_true", help="re-read the four local .fsp files"
    )
    if parser.parse_args().projects:
        read_projects()
        audit().to_csv(HERE / "single_summary.csv", index=False)
    else:
        pd.testing.assert_frame_equal(audit(), pd.read_csv(HERE / "single_summary.csv"))
