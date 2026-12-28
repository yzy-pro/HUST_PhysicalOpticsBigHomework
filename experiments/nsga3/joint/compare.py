"""Check identical wavelengths, inputs and error offsets before comparing extrema."""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd

from archive import KEY, combined
from checks import BAND, POLS, require
from geometry import ERRORS, HERE, device
from shortlist import KEY as MODE_KEY

CHANNELS = ["er_db", "il_db", "pce", "target"]


def matched(band):
    primary = pd.read_csv(HERE / "mode_band.csv")
    # Select an exact geometry, not just the member ranked first in a search arm.
    names = set(band.design) - set(primary.design)
    if "H" in names:
        from tolerance import read_sweep

        data, _ = read_sweep(["H"], 4)
        primary = pd.concat([primary, data.drop(columns="mesh")])
    if names & {"P", "Q"}:
        cfg = json.loads((HERE / "narrow_choices.json").read_text())
        pts = pd.read_csv(HERE / "narrow_mode_band.csv")
        for key in sorted(names & {"P", "Q"}):
            tags = [k for k, v in cfg.items() if v == device(key).as_json()]
            require(len(tags) == 1, f"ambiguous or missing geometry {key}")
            primary = pd.concat(
                [primary, pts[pts.design == tags[0]].assign(design=key)]
            )
    if "G" in names:
        from graded_search import check_archive

        choices, graded = check_archive()
        require(choices["G"] == device("G"), "graded selection changed")
        primary = pd.concat([primary, graded[graded.design == "G"]])
    # W has different ports and error coordinates. Its separate study uses process_report.py.
    runs = band[
        (band.design != "W") & band.case.isin(["N", "X", "V"]) & band.lambda_nm.isin([1530, 1550, 1565])
    ].copy()
    runs[["dh", "gx", "gy"]] = [ERRORS[k] for k in runs.case]
    matches = runs.merge(
        primary, on=["design", *MODE_KEY], suffixes=("_fdtd", "_mode"), validate="m:1"
    )
    require(len(matches) == len(runs), "unmatched FDTD samples")
    rows = []
    for key, group in matches.groupby(KEY):
        require(len(group) == 6, "missing matched frequencies")
        rows.append(
            [
                *key,
                *[
                    op(group[metric + "_" + method])
                    for metric, op in zip(CHANNELS, [min, max, min, min], strict=True)
                    for method in ("mode", "fdtd")
                ],
            ]
        )
    return pd.DataFrame(
        rows,
        columns=[
            *KEY,
            *[
                f"{metric}_{method}"
                for metric in CHANNELS
                for method in ("mode", "fdtd")
            ],
        ],
    )


def check_set(band, designs, cases, grids):
    x = band.loc[
        band.design.isin(designs) & band.case.isin(cases) & band.xy.isin(grids)
    ]
    fields = [*KEY, "pol", "lambda_nm"]
    expected = set(product(designs, cases, grids, POLS, BAND))
    require(
        len(x) == len(expected)
        and set(x[fields].itertuples(index=False, name=None)) == expected,
        f"check coverage for {designs}, {cases}, {grids}",
    )
    return x


def differences(band, group, column, a, b):
    """Subtract b from a at paired points, keeping track of sign and the full range."""
    keys = [*group, "pol", "lambda_nm"]
    x = band.loc[band[column] == a, keys + CHANNELS]
    y = band.loc[band[column] == b, keys + CHANNELS]
    z = x.merge(y, on=keys, validate="1:1", suffixes=("_a", "_b"))
    require(len(z) == len(x) == len(y) > 0, "missing pairs")
    records = []
    for index, points in z.groupby(group):
        require(len(points) == 2 * len(BAND), "wrong sample size")
        for m in CHANNELS:
            delta = points[m + "_a"] - points[m + "_b"]
            worst = points.loc[delta.abs().idxmax()]
            records.append(
                [
                    *index,
                    a,
                    b,
                    m,
                    float(delta.min()),
                    float(delta.max()),
                    int((delta > 0).sum()),
                    int((delta < 0).sum()),
                    worst.pol,
                    worst.lambda_nm,
                ]
            )
    return pd.DataFrame(
        records,
        columns=[
            *group,
            "a",
            "b",
            "metric",
            "min_a_minus_b",
            "max_a_minus_b",
            "a_greater",
            "a_smaller",
            "peak_pol",
            "peak_wl",
        ],
    )


def intervals(samples):
    """All contiguous groups of accepted integer wavelengths, without bridging holes."""
    vals = np.sort(np.unique(samples))
    if not vals.size:
        return "none"
    pieces = np.split(vals, np.flatnonzero(np.diff(vals) > 1) + 1)
    return ",".join(str(p[0]) if len(p) == 1 else f"{p[0]}-{p[-1]}" for p in pieces)


def windows(subset):
    """Require simultaneous acceptance of both inputs, then cases and meshes."""
    rows = []
    for design, d in subset.groupby("design"):
        for xy in sorted(d.xy.unique(), reverse=True) + ["all"]:
            x = d if xy == "all" else d[d.xy == xy]
            for label in ("N", "V", "X", "NVX"):
                z = x if label == "NVX" else x[x.case == label]
                paired = z.groupby("lambda_nm").agg(
                    er=("er_db", "min"), il=("il_db", "max"), pce=("pce", "min")
                )
                basic = (paired.er > 20) & (paired.il <= 0.4)
                strict = basic & (paired.pce >= 0.999)
                rows.append(
                    [
                        design,
                        str(xy),
                        label,
                        len(z),
                        paired.er.min(),
                        paired.il.max(),
                        basic.sum(),
                        intervals(paired.index[basic]),
                        strict.sum(),
                        intervals(paired.index[strict]),
                    ]
                )
    return pd.DataFrame(
        rows,
        columns=[
            "design",
            "xy",
            "cases",
            "points",
            "min_er_db",
            "max_il_db",
            "basic_nm_count",
            "basic_samples_nm",
            "strict_nm_count",
            "strict_samples_nm",
        ],
    )


def results(band, designs, grids):
    subset = check_set(band, designs, ["N", "V", "X"], grids)
    pairs = [("P", "Q")] + [(key, "P") for key in ("H", "G") if key in designs]
    return {
        "matched": matched(band),
        "mesh_deltas": pd.concat(
            [
                differences(subset, ["design", "case"], "xy", fine, coarse)
                for fine, coarse in zip(grids[1:], grids)
            ],
            ignore_index=True,
        ),
        "candidate_deltas": pd.concat(
            [differences(subset, ["case", "xy"], "design", a, b) for a, b in pairs],
            ignore_index=True,
        ),
        "spectral_windows": windows(subset),
    }


def main(export):
    band, summary = combined()
    designs = ["P", "Q"] + [key for key in ("H", "G") if key in set(band.design)]
    tables = results(band, designs, [15, 12, 10])
    for label, df in tables.items():
        dest = HERE / f"{label}.csv"
        if export:
            df.to_csv(dest, index=False)
        pd.testing.assert_frame_equal(df, pd.read_csv(dest), atol=1e-10, rtol=1e-9)
    print(
        summary.sort_values(KEY)[
            [*KEY, "min_er_db", "min_pce", "max_il_db", "min_target", "basic", "strict"]
        ]
        .round(6)
        .to_string(index=False)
    )
    print(
        tables["mesh_deltas"].query("metric=='er_db'").round(5).to_string(index=False)
    )
    print(
        tables["spectral_windows"].query("cases=='NVX'").round(5).to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    main(parser.parse_args().export)
