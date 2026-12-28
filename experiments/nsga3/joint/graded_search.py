"""Deterministic length refinement for the 6,624 monotone three-step profiles."""

import argparse
import json
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from checks import POLS, require
from geometry import HERE, Graded, device
from graded_sections import CORES, POINTS, ROOT, STAGES, STAIRS, path
from optimize import METRICS, direct, evaluate, powers
from sections import validate
from shortlist import KEY, score

# Each row identifies a profile of wire 1 and wire 3, plus a central width pair.
PROFILES = [
    (a, b, c, k)
    for a, b, c, k in product(*STAGES, CORES)
    if a[2] <= b[2] <= c[2] <= k[0] and a[3] >= b[3] >= c[3] >= k[1]
]
FAMILIES = np.array([[1 + STAIRS.index(v) for v in p[:3]] for p in PROFILES])
CENTERS = np.arange(len(CORES)) + len(STAIRS) + 1
CODES = np.array([[i, CORES.index(p[-1])] for i, p in enumerate(PROFILES)])
GEOM = ["a1", "a2", "a3", "b1", "b2", "b3", "left", "right", "t1", "t2", "t3", "core"]
BASE = Graded(**vars(device("P")), left_steps=(180,) * 3, right_steps=(180,) * 3)


def decode(x):
    a, b, c, pair = PROFILES[x[0]]
    require(CORES[x[1]] == pair, "profile/core mismatch")
    return Graded(
        (145, 110, 80),
        tuple(int(z) * 20 for z in x[2:5]),
        180,
        int(x[5]) * 20,
        *pair,
        tuple(v[2] for v in (a, b, c)),
        tuple(v[3] for v in (a, b, c)),
    )


def encode(d):
    i = PROFILES.index((*d.stairs, (d.left, d.right)))
    x = np.array([*CODES[i], *(n // 20 for n in (*d.steps, d.core))])
    require(decode(x) == d, "off-grid device")
    return x


def from_row(row):
    return Graded(
        (145, 110, 80),
        tuple(int(row[k]) for k in GEOM[8:11]),
        180,
        int(row.core),
        int(row.left),
        int(row.right),
        tuple(int(row[k]) for k in GEOM[:3]),
        tuple(int(row[k]) for k in GEOM[3:6]),
    )


def tables(points):
    mats, beta, nominal = [], [], []
    for pt in points:
        with np.load(path(pt)) as f:
            validate(f, pt, STAIRS, CORES, 4)
            n = f["n"]
            mats.append(f["links"])
            beta.append(-2 * np.pi * (n[:, 0] - n[:, 1]) / pt[-1])
            nominal.append(pt[:3] == (0, 50, 50))
    return np.stack(mats), np.stack(beta), np.array(nominal), FAMILIES, CENTERS


def merit(y, guard):
    # Soft penalty only for the starting points and local search. Selection uses hard limits.
    v = y[:, 0] - 100 * np.maximum(y[:, 1] - 0.4, 0)
    if guard:
        v -= np.maximum(30 - y[:, 3], 0) + 80 * np.maximum(y[:, 4] - 0.2, 0)
    return v


def coarse():
    # Length unit 20 nm. The central length always remains an even number of units.
    lengths = np.array(
        list(
            product(
                (20, 40, 60),
                (20, 40, 60, 80),
                (20, 40, 60, 90, 120),
                range(300, 551, 6),
            )
        )
    )
    lengths = lengths[2 * lengths[:, :3].sum(axis=1) + lengths[:, 3] <= 1100]
    tab = tables(POINTS[:9])
    print(len(CODES), "profiles x", len(lengths), "length tuples", flush=True)
    seeds = []
    for start in range(0, len(CODES), 64):
        codes = CODES[start : start + 64]
        x = np.column_stack(
            (np.repeat(codes, len(lengths), axis=0), np.tile(lengths, (len(codes), 1)))
        )
        y = evaluate(x, *tab)
        for guard in (False, True):
            pick = merit(y, guard).reshape(len(codes), -1).argmax(axis=1)
            seeds.append(x[np.arange(len(codes)) * len(lengths) + pick])
        if start % 1024 == 0:
            print(start, "profiles completed", flush=True)
    seeds = np.vstack(seeds)
    # Consecutive batches contain the free and guarded winners, respectively.
    order = np.argsort(seeds[:, 0], kind="stable")
    seeds = seeds[order].reshape(-1, 2, 6)
    for i in (0, 1):
        np.testing.assert_array_equal(seeds[:, i, :2], CODES)
    return seeds


def local(seeds, tab, guard):
    x = seeds.copy()
    # Each pass tests every neighboring tuple including the current design.
    offsets = np.array(list(product((0, -1, 1), repeat=4)))
    for scale in (8, 4, 2, 1):
        delta = offsets * [scale, scale, scale, max(2, scale)]
        for repeat in range(4):
            changes = 0
            for start in range(0, len(x), 384):
                batch = x[start : start + 384]
                trial = np.repeat(batch[:, None, :], len(delta), axis=1)
                trial[:, :, 2:] += delta
                valid = ((trial[:, :, 2:5] >= 20) & (trial[:, :, 2:5] <= 150)).all(
                    axis=2
                )
                valid &= (trial[:, :, 5] >= 300) & (
                    2 * trial[:, :, 2:5].sum(axis=2) + trial[:, :, 5] <= 1100
                )
                value = np.full(valid.shape, -np.inf)
                value[valid] = merit(evaluate(trial[valid], *tab), guard)
                best = value.argmax(axis=1)
                changes += np.count_nonzero(best)
                batch[:] = trial[np.arange(len(batch)), best]
            print(
                "guard",
                guard,
                "step",
                scale * 20,
                "nm, pass",
                repeat + 1,
                "moves",
                changes,
                flush=True,
            )
            if not changes:
                break
    return x


def detail(devices, points=POINTS):
    rows = []
    for pt in points:
        with np.load(path(pt)) as f:
            validate(f, pt, STAIRS, CORES, 4)
            n, links = f["n"], f["links"]
            beta = -2 * np.pi * (n[:, 0] - n[:, 1]) / pt[-1]
            for name, d in devices.items():
                a = direct(d, links, n, pt[-1], STAIRS, CORES)
                b = (
                    np.array(powers(encode(d), links, beta, FAMILIES, CENTERS))
                    .reshape(2, 2)
                    .T
                )
                np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)
                for i, pol in enumerate(POLS):
                    s, t = a[i, i], a[1 - i, i]
                    rows.append(
                        [
                            name,
                            *pt,
                            pol,
                            t,
                            s,
                            10 * np.log10(t / s),
                            t / (t + s),
                            -10 * np.log10(t + s),
                        ]
                    )
    return pd.DataFrame(
        rows, columns=["design", *KEY, "target", "residual", "er_db", "pce", "il_db"]
    )


def check_reference(points=POINTS):
    # The same P device was solved with a completely different list of neighboring sections.
    old = pd.read_csv(HERE / "narrow_mode_band.csv").query("design=='paired'")
    new = detail({"P": BASE}, points)
    both = new.merge(old, on=KEY, validate="1:1")
    require(len(both) == 2 * len(points), "unmatched P reference")
    for c in ("target", "residual", "er_db", "pce", "il_db"):
        np.testing.assert_allclose(both[c + "_x"], both[c + "_y"], atol=1e-6, rtol=0)
    print(
        "P repeat, max ER difference",
        abs(both.er_db_x - both.er_db_y).max(),
        flush=True,
    )


def ranking(x, tab):
    x = np.unique(x, axis=0)
    y = evaluate(x, *tab)
    rows = []
    for code, values in zip(x, y, strict=True):
        d = decode(code)
        rows.append(
            [
                *d.left_steps,
                *d.right_steps,
                d.left,
                d.right,
                *d.steps,
                d.core,
                d.length,
                *values,
            ]
        )
    return pd.DataFrame(rows, columns=[*GEOM, "length", *METRICS]).sort_values(
        ["min_er", "max_il", "min_target"],
        ascending=[False, True, False],
        ignore_index=True,
    )


def winners(df):
    valid = df[df.max_il <= 0.40]
    guarded = valid[(valid.nom_er >= 30) & (valid.nom_il <= 0.2)]
    require(not guarded.empty, "no guarded design")
    print("guarded", len(guarded), "passing ER", sum(guarded.min_er > 20), flush=True)
    for pool in (valid, guarded):
        print(pool.head(3).round(6).to_string(index=False))
    g = from_row(guarded.iloc[0])
    return {
        "G": g,
        "unconstrained": from_row(valid.iloc[0]),
        "P": BASE,
        "abrupt": replace(g, left_steps=(180,) * 3, right_steps=(180,) * 3),
    }


def run(mode):
    dest = ROOT / "seeds.npy"
    if mode == "coarse":
        check_reference(POINTS[:9])
        seeds = coarse()
        np.save(dest, seeds)
        winners(ranking(seeds.reshape(-1, 6), tables(POINTS[:9])))
        return
    if mode == "search":
        check_reference()
        tab = tables(POINTS)
        seeds = np.load(dest)
        require(seeds.shape == (len(PROFILES), 2, 6), "incorrect seed array")
        solutions = [local(seeds[:, int(g)], tab, g) for g in (False, True)]
        df = ranking(np.vstack([seeds.reshape(-1, 6), *solutions, encode(BASE)]), tab)
        # Archive a reproducible shortlist, not all intermediate arrays.
        guards = df[(df.nom_er >= 30) & (df.nom_il <= 0.2) & (df.max_il <= 0.4)]
        leaders = pd.concat(
            [df.head(100), guards.head(100), guards.groupby(["left", "right"]).head(1)]
        )
        leaders = leaders.drop_duplicates(GEOM).sort_index()
        devices = winners(df)
        data = detail(devices)
        for filename, values in [
            ("graded_leaders.csv", leaders),
            ("graded_band.csv", data),
        ]:
            outfile = HERE / filename
            if outfile.exists():
                pd.testing.assert_frame_equal(
                    values.reset_index(drop=True), pd.read_csv(outfile)
                )
            else:
                values.to_csv(outfile, index=False)
    devices, _ = check_archive()
    cfg = HERE / "graded_selected.json"
    chosen = {"G": devices["G"].as_json()}
    if mode == "freeze" and not cfg.exists():
        cfg.write_text(json.dumps(chosen, indent=2) + "\n")
    if cfg.exists():
        require(
            json.loads(cfg.read_text()) == chosen and device("G") == devices["G"],
            "graded geometry changed",
        )


def check_archive():
    df = pd.read_csv(HERE / "graded_leaders.csv")
    require(df.min_er.is_monotonic_decreasing and not df.duplicated(GEOM).any(), "rank")
    for _, r in df.iterrows():
        require(from_row(r).length == r.length, "length mismatch")
    devices = winners(df)
    data = pd.read_csv(HERE / "graded_band.csv")
    require(set(data.design) == set(devices), "incomplete graded table")
    expected = {(*pt, p) for pt in POINTS for p in POLS}
    for name, d in devices.items():
        v = data[data.design == name]
        require(
            len(v) == 72 and set(v[KEY].itertuples(index=False, name=None)) == expected,
            name,
        )
        total = v.target + v.residual
        require(
            (v.target > 0).all()
            and (v.residual > 0).all()
            and (total <= 1.00001).all(),
            "power",
        )
        for a, b in [
            (v.pce, v.target / total),
            (v.er_db, 10 * np.log10(v.target / v.residual)),
            (v.il_db, -10 * np.log10(total)),
        ]:
            np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)
        if name in ("G", "unconstrained"):
            row = next(r for _, r in df.iterrows() if from_row(r) == d)
            np.testing.assert_allclose(
                score(v), row[METRICS].astype(float), atol=1e-7, rtol=0
            )
        print(name, d, np.round(score(v), 6))
    return devices, data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "mode",
        choices=["coarse", "search", "verify", "freeze"],
        default="verify",
        nargs="?",
    )
    run(cli.parse_args().mode)
