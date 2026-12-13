"""One intermediate section at each interface. Forward-mode screening only."""

import argparse
import csv
from pathlib import Path

import numpy as np

from lum_geometry import API, CONFIG, NM, P, start
from lumerical_mode import OUT
from project_modes import extract, inner, setup_fde

PLAN = CONFIG["plan"]["transition"]
OPT = CONFIG["plan"]["optimization"]
BASE = P["rotation_length_nm"]
WL = OPT["coarse_wavelengths_nm"]
T = PLAN["shoulder_nm"]
SIDES = PLAN["corner_sides_nm"]
CORES = range(BASE - 2 * T, BASE + 1, PLAN["core_step_nm"])


def overlap(left, right, area):
    return np.array([[inner(l, r, area) for r in right] for l in left])


def solve(app, step, wavelengths=WL, sizes=SIDES):
    app.newproject()
    setup_fde(app, step)
    gap = P["vertical_slot_thickness_nm"]
    side = P["wire_side_nm"]
    for wl in wavelengths:
        app.setnamed("wire4", "enabled", 1)
        app.setnamed("wire4", "x max", (gap / 2 + side) * NM)
        app.setnamed("wire4", "y max", (gap + 2 * side) * NM)
        app.select("FDE")
        app.setanalysis("wavelength", wl * NM)
        _, te, ports, grid, area = extract(app)
        if max(te) < 0.90 or min(te) > 0.10:
            raise ValueError(f"Ambiguous TE/TM: {te}")
        ports = [ports[np.argmax(te)], ports[np.argmin(te)]]
        for width in [0, *sizes]:
            app.switchtolayout()
            app.setnamed("wire4", "enabled", int(width > 0))
            if width:
                app.setnamed("wire4", "x max", (gap / 2 + width) * NM)
                app.setnamed("wire4", "y max", (gap + side + width) * NM)
                bounds = [
                    app.getnamed("wire4", q) / NM
                    for q in ["x min", "y min", "x span", "y span"]
                ]
                np.testing.assert_allclose(
                    bounds, [gap / 2, side + gap, width, width], atol=1e-6
                )
            ns, _, modes, axes, _ = extract(app)
            for x, y in zip(grid, axes, strict=True):
                np.testing.assert_allclose(x, y, atol=1e-15, rtol=0)
            if not width:
                core_n, core = ns, modes
                a = overlap(core, ports, area)
                b = np.eye(2)
            else:
                a = overlap(modes, ports, area)
                b = overlap(core, modes, area)
            print(step, wl, width, ns, flush=True)
            yield wl, width, core_n, ns, a, b
        app.switchtolayout()


def cache(app, step, sizes=SIDES, stem="steps"):
    records = list(solve(app, step, sizes=sizes))
    columns = dict(
        zip(
            ["wl", "width", "core_n", "n", "a", "b"],
            zip(*records, strict=True),
            strict=True,
        )
    )
    np.savez_compressed(OUT / f"{stem}_d{step}.npz", **columns)


def phase(n, length, wl):
    return np.diag(np.exp(-2j * np.pi * (np.asarray(n) - n[1]) * length / wl))


def transfer(wl, core_n, n, a, b, length, t):
    d = phase(n, t, wl)
    return a.conj().T @ d @ b.conj().T @ phase(core_n, length, wl) @ b @ d @ a


def metrics(field):
    power = abs(field) ** 2
    total = power.sum(axis=0)
    if not np.all((total > 0) & (total <= 1.000001)):
        raise ValueError("Check transmitted power")
    pce = power[[1, 0], [0, 1]] / total
    il = -10 * np.log10(total)
    return pce, il


def screen(step):
    samples = {}
    with np.load(OUT / f"steps_d{step}.npz") as f:
        for wl, width, core_n, n, a, b in zip(
            *(f[k] for k in ["wl", "width", "core_n", "n", "a", "b"]), strict=True
        ):
            for length in CORES if width else [BASE]:
                field = transfer(wl, core_n, n, a, b, length, T if width else 0)
                pce, il = metrics(field)
                samples.setdefault((width, length), []).append((wl, pce, il))
    rows = []
    for (width, length), points in samples.items():
        wavelengths, pce, il = zip(*points, strict=True)
        np.testing.assert_array_equal(wavelengths, WL)
        rows.append(
            {
                "step_nm": step,
                "side_nm": width,
                "core_nm": length,
                "total_nm": length + (2 * T if width else 0),
                "min_pce": np.min(pce),
                "max_il_db": np.max(il),
            }
        )
    if len(rows) != 1 + len(SIDES) * len(CORES):
        raise ValueError("Incomplete sweep")
    with (OUT / f"steps_d{step}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    return rows


def combine(tables):
    """Compare identical dimensions across MODE grids, not two independently tuned optima."""
    index = [{(r["side_nm"], r["core_nm"]): r for r in table} for table in tables]
    if len(index) < 2 or any(table.keys() != index[0].keys() for table in index):
        raise ValueError("Different candidates across meshes")
    rows = []
    for key in index[0]:
        worst = max(table[key]["max_il_db"] for table in index)
        rows.append(
            {
                "side_nm": key[0],
                "core_nm": key[1],
                "total_nm": index[0][key]["total_nm"],
                "min_pce": min(table[key]["min_pce"] for table in index),
                "max_il_db": worst,
                "feasible": worst <= OPT["max_il_db"],
            }
        )
    return rows


def select(rows):
    eligible = [r for r in rows if r["feasible"]]
    if eligible:
        return max(
            eligible, key=lambda r: (r["min_pce"], -r["max_il_db"], -r["total_nm"])
        )
    # A diagnostic candidate only: never treat the relaxed screen as satisfying IL.
    threshold = 1 / (1 + 10 ** (-CONFIG["targets"]["er_threshold_db"] / 10))
    passing = [r for r in rows if r["min_pce"] > threshold]
    if not passing:
        raise ValueError("No design satisfies the ER threshold")
    return min(passing, key=lambda r: (r["max_il_db"], -r["min_pce"]))


def compare(tables):
    rows = combine(tables)
    with (OUT / "steps_joint.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    best = [
        max([r for r in rows if r["side_nm"] == w], key=lambda r: r["min_pce"])
        for w in [0, *SIDES]
    ]
    for r in best:
        print(r)
    chosen = select([r for r in rows if r["side_nm"]])
    print(
        "Candidate:",
        chosen,
        "pass count",
        sum(r["feasible"] for r in rows if r["side_nm"]),
    )
    for table in tables:
        print("Direct:", table[0])
        print(
            "Same dimensions:",
            next(
                r
                for r in table
                if (r["side_nm"], r["core_nm"])
                == (chosen["side_nm"], chosen["core_nm"])
            ),
        )
    return rows, chosen


def dense(app, chosen, coarse):
    """Independent 1 nm check of the preselected geometry; no reselection."""
    step = min(PLAN["mode_steps_nm"])
    lo, hi = CONFIG["targets"]["c_band_nm"]
    wavelengths = list(range(lo, hi + 1, OPT["validation_step_nm"]))
    rows = []
    for wl, width, core_n, n, a, b in solve(
        app, step, wavelengths, [chosen["side_nm"]]
    ):
        core = chosen["core_nm"] if width else BASE
        field = transfer(wl, core_n, n, a, b, core, T if width else 0)
        eta, il = metrics(field)
        for i, pol in enumerate(["TE", "TM"]):
            rows.append(
                {
                    "step_nm": step,
                    "lambda_nm": wl,
                    "input": pol,
                    "side_nm": width,
                    "core_nm": core,
                    "pce": eta[i],
                    "il_db": il[i],
                }
            )
    if len(rows) != 4 * len(wavelengths):
        raise ValueError("Missing samples in independent check")
    for width in (0, chosen["side_nm"]):
        case = [r for r in rows if r["side_nm"] == width]
        ref = next(
            r
            for r in coarse
            if r["side_nm"] == width and r["core_nm"] == case[0]["core_nm"]
        )
        subset = [r for r in case if r["lambda_nm"] in WL]
        for field, op, key in [("pce", min, "min_pce"), ("il_db", max, "max_il_db")]:
            np.testing.assert_allclose(
                op(r[field] for r in subset), ref[key], rtol=0, atol=1e-5
            )
            print(op(case, key=lambda r: r[field]))
    with (OUT / f"steps_dense_d{step}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", type=Path, default=API)
    parser.add_argument("--read", action="store_true")
    parser.add_argument(
        "--dense",
        action="store_true",
        help="Read the coarse caches and solve a fresh 1 nm sweep on the finer MODE grid",
    )
    args = parser.parse_args()
    if args.read and args.dense:
        parser.error("--dense requires MODE, not --read")
    OUT.mkdir(parents=True, exist_ok=True)
    tables = []
    for step in PLAN["mode_steps_nm"]:
        if not (args.read or args.dense):
            with start("MODE", args.api) as app:
                cache(app, step)
        tables.append(screen(step))
    _, chosen = compare(tables)
    if args.dense:
        with start("MODE", args.api) as app:
            dense(
                app,
                chosen,
                tables[PLAN["mode_steps_nm"].index(min(PLAN["mode_steps_nm"]))],
            )
