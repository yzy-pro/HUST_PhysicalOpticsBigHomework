"""Independently solve intermediate error points for fixed, preselected devices."""

import argparse
from itertools import product

import numpy as np
import pandas as pd

from checks import POLS, require, summarize
from geometry import HERE, device
from optimize import direct
from sections import CACHE, generate, validate

WAVES = (1530, 1550, 1565)


def conditions(step):
    if step == 4:
        # Full rectangular holdout grid, including the original 12 cases.
        return list(product(range(-2, 3), (50, 51, 52), (50, 51, 52)))
    if step == 2:
        # Both opposed diagonals of the box, 0.25 nm interval; origin shared.
        return [(0, 50, 50)] + [
            pt
            for i in range(1, 9)
            for pt in [(-i / 4, 50, 50 + i / 4), (i / 4, 50 + i / 4, 50)]
        ]
    raise ValueError("expected a 2 or 4 nm local mesh")


def filename(names, step, pt):
    h, x, y, wl = pt
    return (
        CACHE
        / ("holdout_" + "_".join(names))
        / f"d{step}_h{h:+.2f}_x{x:.2f}_y{y:.2f}_w{wl}.npz"
    )


def calculate(names, step, library_names=None):
    designs = {k: device(k) for k in names}
    library_names = library_names or names
    library = [device(k) for k in library_names]
    stairs = sorted({s for d in library for s in d.stairs})
    cores = sorted({(d.left, d.right) for d in library})
    points = [(*point, w) for point in conditions(step) for w in WAVES]
    jobs = [(filename(library_names, step, pt), pt) for pt in points]
    generate(jobs, stairs, cores, step)
    data = []
    for path, pt in jobs:
        dh, gx, gy, wl = pt
        with np.load(path) as f:
            validate(f, pt, stairs, cores, step)
            n, links = f["n"], f["links"]
            for key, d in designs.items():
                p = direct(d, links, n, wl, stairs, cores)
                for i, pol in enumerate(POLS):
                    t, s = p[1 - i, i], p[i, i]
                    require(
                        t > 0 and s > 0 and t + s <= 1.00001, "invalid modal powers"
                    )
                    data.append(
                        [
                            key,
                            step,
                            dh,
                            gx,
                            gy,
                            wl,
                            pol,
                            t,
                            s,
                            10 * np.log10(t / s),
                            t / (t + s),
                            -10 * np.log10(t + s),
                        ]
                    )
    return pd.DataFrame(
        data,
        columns=[
            "design",
            "mesh",
            "dh",
            "gx",
            "gy",
            "lambda_nm",
            "pol",
            "target",
            "residual",
            "er_db",
            "pce",
            "il_db",
        ],
    )


def audit(data, names, step):
    require(
        set(data.design) == set(names) and data.mesh.eq(step).all(),
        "wrong designs or mesh",
    )
    for _, x in data.groupby("design"):
        require(
            set(x[["dh", "gx", "gy"]].itertuples(index=False, name=None))
            == set(conditions(step)),
            "missing errors",
        )
    total = data.target + data.residual
    require(
        (data.target > 0).all()
        and (data.residual > 0).all()
        and (total <= 1.00001).all(),
        "power",
    )
    np.testing.assert_allclose(
        10 * np.log10(data.target / data.residual), data.er_db, rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(data.target / total, data.pce, rtol=0, atol=1e-10)
    np.testing.assert_allclose(-10 * np.log10(total), data.il_db, rtol=0, atol=1e-9)
    return summarize(data, ["design", "mesh", "dh", "gx", "gy"], WAVES)


def read_sweep(names, step):
    stem = "tolerance_" + "_".join(names) + f"_d{step}"
    data = pd.read_csv(HERE / (stem + ".csv"))
    result = audit(data, names, step)
    pd.testing.assert_frame_equal(
        result, pd.read_csv(HERE / (stem + "_summary.csv")), rtol=1e-9, atol=1e-10
    )
    return data, result


def read_study(include_graded, include_h=False):
    """Combine separately solved sweeps. Recheck the five common locations."""
    frames = []
    for step, names in [(4, ["P", "Q", "E", "B", "R", "S135"]), (2, ["P", "Q", "E"])]:
        frames.append(read_sweep(names, step)[1])
        if include_h:
            frames.append(read_sweep(["H"], step)[1])
        if include_graded:
            frames.append(read_sweep(["G"], step)[1])
    d = pd.concat(frames, ignore_index=True)
    keys = ["design", "dh", "gx", "gy"]
    shared = (
        d.loc[d.mesh == 4]
        .astype(dict.fromkeys(keys[1:], float))
        .merge(d.loc[d.mesh == 2], on=keys, validate="1:1", suffixes=("_4", "_2"))
    )
    require(
        len(shared) == 5 * (3 + int(include_graded) + int(include_h)),
        "missing crossover points",
    )
    d["all_basic"] = d.basic == d.points
    d["all_strict"] = d.strict == d.points
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", nargs="+")
    parser.add_argument("--mesh", type=int, choices=[2, 4], required=True)
    parser.add_argument("--solve", action="store_true")
    opts = parser.parse_args()
    stem = "tolerance_" + "_".join(opts.designs) + f"_d{opts.mesh}"
    csv = HERE / (stem + ".csv")
    stats = HERE / (stem + "_summary.csv")
    if opts.solve:
        d = calculate(opts.designs, opts.mesh)
        result = audit(d, opts.designs, opts.mesh)
        d.to_csv(csv, index=False)
        result.to_csv(stats, index=False)
    _, result = read_sweep(opts.designs, opts.mesh)
    print(
        result.groupby("design").agg(
            {
                "min_er_db": "min",
                "max_il_db": "max",
                "min_pce": "min",
                "min_target": "min",
                "basic": "sum",
                "strict": "sum",
                "points": "sum",
            }
        )
    )
    print(
        result.loc[result.groupby("design").min_er_db.idxmin()].to_string(index=False)
    )
