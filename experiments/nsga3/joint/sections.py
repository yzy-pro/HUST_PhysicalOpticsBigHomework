"""MODE library for a square first stair followed by two narrower etched stairs.

All cross sections belonging to a case use a single mesh. Coordinates in nm.
"""

import argparse
import sys
from itertools import combinations, product
from pathlib import Path
from time import ctime

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from library import CASES, NM, C, W, extract, overlap, setup_fde, start

# (width, nominal height) of wire 4. Width/height of a square change
# together only during design. Fabrication dh changes the top layer height.
TRIPLES = [v for v in combinations(W[1:], 3) if min(-np.diff((180, *v))) >= 25]
SQUARES = list(range(120, 161, 5))
STAIRS = sorted(
    {(w, 180) for w in W[1:]}
    | {(a, a) for a in SQUARES}
    | {(w, a) for a, b, c in TRIPLES for w in (b, c)}
)
# (upper left width, lower right width). First include the old family.
CORES = [(w, 180) for w in C] + list(product(C, [190, 200, 210, 220, 230]))
# Paired narrowing of the bottom-right wire compensates the widened upper-left.
# Keep all old references available for side-by-side checks on the new runs.
NARROW = [(w, 180) for w in C] + list(
    product([210, 220, 225, 230, 235, 240], range(140, 180, 5))
)
NARROW += [(w, r) for w in (225, 230, 235, 240) for r in (148, 152, 158, 162)]
CACHE = BASE / "mode" / "joint"
GRID = 540


def gaps(case):
    g, dh, wl = case
    return (
        dh,
        50 + 2 * (g in ("lateral", "both")),
        50 + 2 * (g in ("vertical", "both")),
        wl,
    )


def filename(point, step=4):
    h, gx, gy, wl = point
    return CACHE / f"d{step}_h{h:+d}_x{gx}_y{gy}_w{wl}.npz"


def solve(app, point, stairs, cores, step=4):
    dh, gx, gy, wl = point
    app.newproject()
    setup_fde(app, step)
    for axis in "xy":
        app.setnamed("core_grid", axis + " span", GRID * NM)
    for i in range(1, 5):
        name = f"wire{i}"
        app.setnamed(name, "x", (-1 if i < 3 else 1) * (90 + gx / 2) * NM)
        if i in (1, 4):
            app.setnamed(name, "y span", (180 + dh) * NM)
            app.setnamed(name, "y", (270 + gy + dh / 2) * NM)
            np.testing.assert_allclose(
                app.getnamed(name, "y min") / NM, 180 + gy, atol=1e-6, rtol=0
            )
    app.select("FDE")
    app.setanalysis("wavelength", wl * NM)
    n, te, ports, axes, area = extract(app)
    if min(te) >= 0.1 or max(te) <= 0.9:
        raise ValueError(f"ambiguous ports at {point}: {te}")
    ids = [np.argmax(te), np.argmin(te)]
    ns = [n[ids]]
    fields = [[ports[i] for i in ids]]
    graded = any(len(s) == 4 for s in stairs)
    for v, step_type in [(s, True) for s in stairs] + [(c, False) for c in cores]:
        app.switchtolayout()
        if step_type:
            u, b, *pair = v
            left, right = pair or (180, 180)
            app.setnamed("wire4", "x max", (gx / 2 + u) * NM)
            app.setnamed("wire4", "y max", (180 + gy + b + dh) * NM)
            bounds = [
                app.getnamed("wire4", k) / NM
                for k in ("x min", "y min", "x span", "y span")
            ]
            np.testing.assert_allclose(
                bounds, [gx / 2, 180 + gy, u, b + dh], atol=1e-6, rtol=0
            )
        else:
            left, right = v
            app.setnamed("wire4", "enabled", 0)
        if not step_type or graded:
            app.setnamed("wire1", "x min", -(gx / 2 + left) * NM)
            app.setnamed("wire3", "x max", (gx / 2 + right) * NM)
            for i, width in [(1, left), (3, right)]:
                np.testing.assert_allclose(
                    app.getnamed(f"wire{i}", "x span") / NM, width, atol=1e-6, rtol=0
                )
                face = "x max" if i == 1 else "x min"
                np.testing.assert_allclose(
                    app.getnamed(f"wire{i}", face) / NM,
                    -gx / 2 if i == 1 else gx / 2,
                    rtol=0,
                    atol=1e-6,
                )
        n, _, f, grid, _ = extract(app)
        if not n[0] > n[1] > 1.444:
            raise ValueError(f"invalid indices {n} at {point}, {v}")
        for x, y in zip(grid, axes, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-15, rtol=0)
        fields.append(f)
        ns.append(n)

    # Only populate transitions used by the optimizer, never link two cores.
    links = np.zeros((len(ns), 1 + len(stairs), 2, 2), complex)
    for j, (w, h, *_) in enumerate(stairs, 1):
        if w == h or (h == 180 and w >= 130):
            links[j, 0] = overlap(fields[j], fields[0], area)
        for i, (wi, hi, *_) in enumerate(stairs, 1):
            if hi == h and wi - w >= 25:
                links[j, i] = overlap(fields[j], fields[i], area)
        if w == h or w <= 105:
            for k in range(len(stairs) + 1, len(ns)):
                links[k, j] = overlap(fields[k], fields[j], area)
    return {
        "point": point,
        "step": step,
        "grid": GRID,
        "te": te[ids],
        "n": ns,
        "links": links,
        "stairs": stairs,
        "cores": cores,
    }


def validate(f, point, stairs, cores, step):
    for key, expect in {
        "point": point,
        "stairs": stairs,
        "cores": cores,
        "step": step,
        "grid": GRID,
    }.items():
        np.testing.assert_array_equal(f[key], expect)
    n = len(stairs) + len(cores) + 1
    if f["n"].shape != (n, 2) or f["links"].shape != (n, len(stairs) + 1, 2, 2):
        raise ValueError("incorrect library size")
    if not np.isfinite(f["links"]).all() or not np.all(f["n"] > 1.444):
        raise ValueError("invalid library")


def generate(jobs, stairs=STAIRS, cores=CORES, step=4):
    todo = []
    for dest, point in jobs:
        if dest.exists():
            with np.load(dest) as f:
                validate(f, point, stairs, cores, step)
        else:
            todo.append((dest, point))
    if not todo:
        return
    with start("MODE") as app:
        for i, (dest, point) in enumerate(todo, 1):
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(ctime(), i, "/", len(todo), dest.name, flush=True)
            data = solve(app, point, stairs, cores, step)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **data)
            with np.load(tmp) as f:
                validate(f, point, stairs, cores, step)
            tmp.replace(dest)
    print(ctime(), "complete", len(todo), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--narrow", action="store_true", help="separate paired-width library"
    )
    cli.add_argument(
        "--pilot", action="store_true", help="three 1530 nm cases with a reduced grid"
    )
    args = cli.parse_args()
    if args.pilot:
        points = [gaps(q) for q in CASES[:3]]
        generate(
            [(CACHE / "pilot" / filename(p).name, p) for p in points],
            [(w, 180) for w in W[1:]] + [(a, a) for a in (130, 135, 145, 155)],
            list(product([210, 220, 230], range(145, 181, 5))),
        )
        sys.exit(0)
    order = sorted(CASES, key=lambda q: (q[:2] not in CASES[:3], q[2], CASES.index(q)))
    cores = NARROW if args.narrow else CORES
    print(len(STAIRS), "stairs,", len(cores), "cores", flush=True)
    folder = CACHE / "narrow" if args.narrow else CACHE
    if args.narrow:
        order = sorted(
            CASES,
            key=lambda q: (q[:2] not in CASES[:3], q[2] == 1550, q[2], CASES.index(q)),
        )
    generate([(folder / filename(gaps(c)).name, gaps(c)) for c in order], STAIRS, cores)
