"""Export a complete group of verified TE/TM jobs and check it offline."""

import argparse
import json
import re

import pandas as pd

from checks import BAND, POLS, require, summarize, verify
from geometry import HERE
from propagate import OUTPUT, SPECTRUM, check_metadata, job, jobs, label

KEY = ["design", "case", "xy"]
KEY_POL = [*KEY, "pol"]


def export(requests):
    frames, metadata = [], []
    for spec in requests:
        name = label(spec)
        meta = json.loads((OUTPUT / (name + ".json")).read_text())
        check_metadata(meta, spec)
        require((OUTPUT / (name + ".fsp")).stat().st_size > 1e6, "missing FSP")
        log = (OUTPUT / (name + "_p0.log")).read_bytes()
        require(b"Simulation completed successfully" in log, "solver failed")
        record = re.search(
            rb"Overall wall time measurements in seconds:\s*([\d.]+)", log
        )
        require(record is not None, "timing not found")
        meta["elapsed_s"] = float(record[1])
        d = verify(pd.read_csv(OUTPUT / (name + ".csv")), SPECTRUM)
        frames.append(d.assign(**{c: spec[c] for c in KEY_POL}))
        metadata.append(meta)
    data = pd.concat(frames, ignore_index=True)
    return data[[*KEY_POL, *[c for c in data if c not in KEY_POL]]], metadata


def audit(data, metadata):
    require(len(data) == len(BAND) * len(metadata) > 0, "row count")
    index = {}
    for rec in metadata:
        spec = rec["spec"]
        key = tuple(spec[k] for k in KEY_POL)
        require(key not in index, f"duplicate {key}")
        check_metadata(rec, job(*key))
        require(rec["elapsed_s"] > 0 and rec["version"], "missing solver metadata")
        index[key] = rec
    for keys, d in data.groupby(KEY_POL):
        require(keys in index, f"unknown spectrum {keys}")
        verify(d, BAND)
    for design, case, xy in sorted({k[:3] for k in index}):
        a, b = [index[design, case, xy, p] for p in POLS]
        for k in (
            "x_cells",
            "y_cells",
            "z_cells",
            "min_dx",
            "min_dy",
            "min_dz",
            "version",
        ):
            require(a[k] == b[k], f"TE/TM difference in {k}")
    summary = summarize(data, KEY, BAND)
    coarse = summarize(data[data.lambda_nm.isin(BAND[::5])], KEY, BAND[::5])
    for c in ("min_er_db", "max_il_db", "min_pce", "min_target"):
        summary[c + "_5nm"] = coarse[c]
    require(
        (summary.min_er_db <= summary.min_er_db_5nm + 1e-9).all(),
        "wrong spectral subset",
    )
    return summary


def table(name, requests=None):
    require(bool(re.fullmatch("[a-z][a-z0-9_]*", name)), "invalid group name")
    csv = HERE / f"{name}_band.csv"
    meta = HERE / f"{name}_runs.json"
    stats = HERE / f"{name}_summary.csv"
    if requests:
        data, records = export(requests)
        result = audit(data, records)
        if meta.exists():
            require(
                json.loads(meta.read_text()) == records,
                "use a new group name for new data",
            )
        data.to_csv(csv, index=False)
        meta.write_text(json.dumps(records, indent=2) + "\n")
        result.to_csv(stats, index=False)
    data = pd.read_csv(csv)
    records = json.loads(meta.read_text())
    result = audit(data, records)
    pd.testing.assert_frame_equal(result, pd.read_csv(stats))
    return data, result


def combined():
    names = sorted(p.name.removesuffix("_runs.json") for p in HERE.glob("*_runs.json"))
    require(names, "no FDTD archive")
    groups = [table(k) for k in names]
    d = pd.concat([z[0] for z in groups], ignore_index=True)
    s = pd.concat([z[1] for z in groups], ignore_index=True)
    require(not s.duplicated(KEY).any(), "overlapping batches")
    return d, s


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", help="all archives when omitted")
    parser.add_argument("--from-runs", metavar="KEY:CASE:XY", nargs="+")
    opts = parser.parse_args()
    if opts.from_runs and not opts.name:
        parser.error("use the archive name before --from-runs")
    _, summary = (
        table(opts.name, list(jobs(opts.from_runs)) if opts.from_runs else None)
        if opts.name
        else combined()
    )
    print(
        summary[
            KEY
            + [
                "min_er_db",
                "er_db_wl",
                "er_db_pol",
                "min_pce",
                "max_il_db",
                "min_target",
                "basic",
                "strict",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
