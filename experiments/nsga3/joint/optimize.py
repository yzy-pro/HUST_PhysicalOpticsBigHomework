"""Joint NSGA-II on discrete cross sections and mirrored transition lengths."""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from numba import njit

from checks import require
from geometry import HERE, Device, device
from sections import (
    CASES,
    CORES,
    NARROW,
    SQUARES,
    STAIRS,
    TRIPLES,
    filename,
    gaps,
    validate,
)

# isort: split
from search import fronts, sort_pop

# A family is a legal ordered set of 1 or 3 stair sections.  The same partial
# etch depth is used on all three in a hybrid, leaving a square first section.
FAMILIES = (
    [((a,), a) for a in SQUARES]
    + [(ws, 180) for ws in TRIPLES]
    + [(ws, ws[0]) for ws in TRIPLES]
)
METRICS = ["min_er", "max_il", "min_target", "nom_er", "nom_il", "nom_target"]
N = 144
GENERATIONS = 120
SEEDS = range(4)


def encode(d, cores=CORES):
    return np.array(
        [
            FAMILIES.index((d.widths, d.height)),
            cores.index((d.left, d.right)),
            *(t // 20 for t in d.steps),
            *([0] * (3 - len(d.steps))),
            d.core // 20,
        ]
    )


def decode(x, cores=CORES):
    widths, height = FAMILIES[x[0]]
    return Device(
        widths,
        tuple(int(t * 20) for t in x[2 : 2 + len(widths)]),
        height,
        int(x[5] * 20),
        *cores[x[1]],
    )


def indices(stairs=STAIRS, cores=CORES):
    ret = np.zeros((len(FAMILIES), 3), dtype=int)
    for i, (widths, h) in enumerate(FAMILIES):
        ret[i, : len(widths)] = [1 + stairs.index((w, h)) for w in widths]
    return ret, np.arange(len(cores)) + 1 + len(stairs)


def cache_file(pt, cores):
    path = filename(pt)
    return path.parent / "narrow" / path.name if cores == NARROW else path


def tables(cases=CASES, cores=CORES):
    n, o, nominal = [], [], []
    for case in cases:
        pt = gaps(case)
        with np.load(cache_file(pt, cores)) as f:
            validate(f, pt, STAIRS, cores, 4)
            n.append(-2 * np.pi * (f["n"][:, 0] - f["n"][:, 1]) / pt[-1])
            o.append(f["links"])
            nominal.append(case[:2] == ("same", 0))
    return np.stack(o), np.stack(n), np.array(nominal), *indices(cores=cores)


@njit
def powers(x, links, beta, families, centers):
    # Left and right products include the same forward phase on paired
    # sections. Reverse projection uses the adjoint, not the inverse.
    l0, l1, l2, l3 = 1.0 + 0j, 0j, 0j, 1.0 + 0j
    r0, r1, r2, r3 = l0, l1, l2, l3
    prev = 0
    for k in range(4):
        i = families[x[0], k] if k < 3 else centers[x[1]]
        if not i:
            continue
        a, b = links[i, prev, 0, 0], links[i, prev, 0, 1]
        c, d = links[i, prev, 1, 0], links[i, prev, 1, 1]
        z = np.exp(1j * beta[i] * 20 * x[k + 2])
        l0, l1, l2, l3 = (
            z * (a * l0 + b * l2),
            z * (a * l1 + b * l3),
            c * l0 + d * l2,
            c * l1 + d * l3,
        )
        if k == 3:
            z = 1.0 + 0j
        a, b, c, d = a.conjugate(), b.conjugate(), c.conjugate(), d.conjugate()
        r0, r1, r2, r3 = (
            z * (r0 * a + r1 * b),
            r0 * c + r1 * d,
            z * (r2 * a + r3 * b),
            r2 * c + r3 * d,
        )
        prev = i
    return (
        abs(r0 * l0 + r1 * l2) ** 2,
        abs(r2 * l0 + r3 * l2) ** 2,
        abs(r0 * l1 + r1 * l3) ** 2,
        abs(r2 * l1 + r3 * l3) ** 2,
    )


@njit
def evaluate(pop, matrices, beta, nominal, families, centers):
    out = np.empty((len(pop), 6))
    for k, x in enumerate(pop):
        er, guided, target, ne, ng, nt = 1e20, 1.0, 1.0, 1e20, 1.0, 1.0
        for i in range(len(beta)):
            s, t, u, v = powers(x, matrices[i], beta[i], families, centers)
            if not (
                0 < s + t <= 1.00001 and 0 < u + v <= 1.00001 and min(s, t, u, v) > 0
            ):
                raise ValueError("invalid transfer matrix or power")
            er = min(er, t / s, u / v)
            guided = min(guided, s + t, u + v)
            target = min(target, t, u)
            if nominal[i]:
                ne = min(ne, t / s, u / v)
                ng = min(ng, s + t, u + v)
                nt = min(nt, t, u)
        out[k] = (
            10 * np.log10(er),
            -10 * np.log10(guided),
            target,
            10 * np.log10(ne),
            -10 * np.log10(ng),
            nt,
        )
    return out


def repair(raw):
    x = np.rint(raw).astype(np.int64)
    single = x[:, 0] < len(SQUARES)
    steps = np.clip(x[:, 2:5], 20, 150)
    steps[single, 1:] = 0
    # Reserve at least 9 um for the core and scale the free part of long steps.
    long = steps.sum(axis=1) > 325
    unbounded = steps[long] - 20
    steps[long] = 20 + np.floor(
        unbounded * (265 / unbounded.sum(axis=1))[:, None] + 1e-9
    )
    x[:, 2:5] = steps
    # The historical single-step comparison uses 16.0 to 17.5 um.
    low = np.where(single, 400, 225)
    high = np.minimum(550 - steps.sum(axis=1), np.where(single, 437, 550))
    x[:, 5] = 2 * np.clip(np.rint(x[:, 5] / 2), low, high)
    x[single, 5] = np.clip(
        np.rint(raw[single, 5]), 800, np.minimum(875, 1100 - 2 * steps[single, 0])
    )
    return x


def search(
    tab,
    seed,
    allowed,
    center_ids,
    seeds,
    size=N,
    gens=GENERATIONS,
    cores=CORES,
    extra=(),
):
    rng = np.random.default_rng(seed)
    x = rng.integers(20, 151, size=(size, 6))
    x[:, 0] = rng.choice(allowed, size)
    x[:, 1] = rng.choice(center_ids, size)
    x[:, 5] = rng.integers(450, 876, size)
    x = repair(x)
    for i, key in enumerate(seeds):
        x[i] = encode(device(key), cores)
    for i, point in enumerate(extra, len(seeds)):
        x[i] = point
    y = evaluate(x, *tab)
    x, y, rank, dist = sort_pop(x, y, size)
    hist = []
    for gen in range(1, gens + 1):
        a, b = rng.integers(size, size=(2, size * 4))
        win = np.where(
            (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (dist[a] > dist[b])), a, b
        )
        p, q = np.split(x[win].astype(float), 2)
        z = np.where(rng.random(p.shape) < 0.5, p, q)
        r = rng.random((len(z), 4))
        beta = np.where(r < 0.5, 2 * r, 1 / (2 - 2 * r)) ** (1 / 6)
        z[:, 2:] += 0.5 * (1 - beta) * (p[:, 2:] + q[:, 2:] - 2 * z[:, 2:])
        z[:, 2:] += (
            (rng.random(r.shape) < 0.3) * rng.normal(size=r.shape) * [10, 10, 10, 22]
        )
        for axis, vals in enumerate((allowed, center_ids)):
            change = rng.random(len(z)) < 0.18
            z[change, axis] = rng.choice(vals, change.sum())
        z = repair(z)
        _, keep = np.unique(np.vstack((x, z)), axis=0, return_index=True)
        z = z[np.sort(keep[keep >= size] - size)[:size]]
        scores = evaluate(z, *tab)
        x, y, rank, dist = sort_pop(np.vstack((x, z)), np.vstack((y, scores)), size)
        hist.append(
            (
                seed,
                gen,
                len(z),
                int((rank == 0).sum()),
                y[:, 0].max(),
                y[:, 1].min(),
                y[:, 2].max(),
            )
        )
    return x, hist


def direct(d, links, n, wl, stairs, cores):
    """Separate, explicit matrix multiplication in physical dimensions."""
    ids = (
        [0]
        + [stairs.index(v) + 1 for v in d.stairs]
        + [len(stairs) + 1 + cores.index((d.left, d.right))]
    )
    phases = [
        np.diag(np.exp(-2j * np.pi * t * (n[j] - n[j, 1]) / wl))
        for t, j in zip((*d.steps, d.core), ids[1:], strict=True)
    ]
    res = np.eye(2, dtype=complex)
    for k, m in enumerate(phases):
        res = m @ links[ids[k + 1], ids[k]] @ res
    for k in reversed(range(len(phases))):
        res = links[ids[k + 1], ids[k]].conj().T @ res
        if k:
            res = phases[k - 1] @ res
    return abs(res) ** 2


def details(devices, cases=CASES, cores=CORES):
    rows = []
    ids = indices(cores=cores)
    for case in cases:
        dh, gx, gy, wl = pt = gaps(case)
        with np.load(cache_file(pt, cores)) as f:
            validate(f, pt, STAIRS, cores, 4)
            n, links = f["n"], f["links"]
            beta = -2 * np.pi * (n[:, 0] - n[:, 1]) / wl
            for key, d in devices.items():
                p = direct(d, links, n, wl, STAIRS, cores)
                alt = (
                    np.array(powers(encode(d, cores), links, beta, *ids))
                    .reshape(2, 2)
                    .T
                )
                np.testing.assert_allclose(p, alt, atol=1e-11, rtol=0)
                for i, pol in enumerate(("TE", "TM")):
                    t, s = p[1 - i, i], p[i, i]
                    rows.append(
                        (
                            key,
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
                        )
                    )
    return pd.DataFrame(
        rows,
        columns=[
            "design",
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


def specs(cores=CORES):
    split = len(SQUARES)
    end = split + len(TRIPLES)
    flat = np.arange(split, end)
    hybrid = np.arange(end, len(FAMILIES))
    all_cores = np.arange(len(cores))
    old_cores = [i for i, (_, r) in enumerate(cores) if r == 180]
    if cores == NARROW:
        return {
            "paired": (flat, all_cores, ["E", "I", "T", "R", "B"]),
            "paired_etch": (hybrid, all_cores, []),
        }
    # Separate arms prevent a potentially useful structure being lost from the combined front.
    return {
        "single": (np.arange(split), all_cores, ["S130", "S135"]),
        "flat": (flat, old_cores, ["E", "I", "T", "R", "B"]),
        "etched": (hybrid, old_cores, []),
        "wide": (flat, all_cores, ["E", "I", "T", "R", "B"]),
        "joint": (hybrid, all_cores, []),
    }


def row(x, cores=CORES):
    d = decode(x, cores)
    return [
        *d.widths,
        *([0] * (3 - len(d.steps))),
        d.height,
        *d.steps,
        *([0] * (3 - len(d.steps))),
        d.core,
        d.left,
        d.right,
        d.length,
    ]


def paired_starts(tab, allowed):
    """Retain one ER leader per central pair, plus its nominally constrained counterpart."""
    widths = [(140, 110, 80), (145, 110, 80), (150, 115, 80), (155, 120, 80)]
    families = [f for f in allowed if FAMILIES[f][0] in widths]
    lengths = np.array(
        list(product([20, 30], [20, 40, 60], range(20, 151, 10), range(450, 571, 4)))
    )
    starts, rows = [], []
    for i, (left, right) in enumerate(NARROW):
        if not (left >= 225 and 145 <= right <= 165):
            continue
        points = np.vstack(
            [
                np.column_stack(
                    (np.full(len(lengths), f), np.full(len(lengths), i), lengths)
                )
                for f in families
            ]
        )
        y = evaluate(points, *tab)
        masks = [
            y[:, 1] <= 0.40,
            (y[:, 1] <= 0.40) & (y[:, 3] >= 30) & (y[:, 4] <= 0.20),
        ]
        for guard, mask in enumerate(masks):
            if mask.any():
                idx = np.flatnonzero(mask)[y[mask, 0].argmax()]
                starts.append(points[idx])
                rows.append(
                    [
                        left,
                        right,
                        len(points),
                        guard,
                        int(mask.sum()),
                        *row(points[idx], NARROW)[:8],
                        *y[idx],
                    ]
                )
    unique = np.unique(np.stack(starts), axis=0)
    require(len(unique) + 5 < N, "insufficient random population")
    return unique, rows


def run(cases, pilot=False, cores=CORES):
    tab = tables(cases, cores)
    prefix = "narrow_" if cores == NARROW else ""
    fronts_out, history, chosen, records = [], [], {}, []
    for arm, (families, centers, seeds) in specs(cores).items():
        final = []
        extra = []
        if cores == NARROW and not pilot:
            extra, rows = paired_starts(tab, families)
            records.extend([[arm, *r] for r in rows])
        for seed in [0] if pilot else SEEDS:
            x, h = search(
                tab,
                seed,
                families,
                centers,
                seeds,
                gens=35 if pilot else GENERATIONS,
                cores=cores,
                extra=extra,
            )
            final.append(x)
            history.extend([(arm, *r) for r in h])
        x = np.unique(np.vstack(final), axis=0)
        y = evaluate(x, *tab)
        f = fronts(y[:, :3] * [-1, 1, -1]) == 0
        order = np.lexsort((-y[f, 2], y[f, 1], -y[f, 0]))
        x, y = x[f][order], y[f][order]
        df = pd.DataFrame(
            [row(v, cores) for v in x],
            columns=[
                "w1",
                "w2",
                "w3",
                "height",
                "t1",
                "t2",
                "t3",
                "core",
                "left",
                "right",
                "length",
            ],
        )
        df[METRICS] = y
        df.insert(0, "arm", arm)
        fronts_out.append(df)
        print(df.head(1).round(5).to_string(index=False), flush=True)
        valid = (y[:, 1] <= 0.4) & (y[:, 4] <= 0.2) & (y[:, 3] >= 30)
        if valid.any():
            idx = np.flatnonzero(valid)[0]
            print("nominal guard", idx, y[idx].round(5), flush=True)
            chosen[arm + "_guard"] = decode(x[idx], cores)
        chosen[arm] = decode(x[0], cores)
    ref = {key: device(key) for key in ("S130", "S135", "B", "R", "E", "I", "T")}
    detail = details({**ref, **chosen}, cases, cores)
    print(
        detail.groupby("design")
        .agg({"er_db": "min", "il_db": "max", "target": "min"})
        .round(6)
    )
    if pilot:
        return
    require(len(cases) == 36, "partial library")
    if records:
        pd.DataFrame(
            records,
            columns=[
                "arm",
                "left",
                "right",
                "tested",
                "guard",
                "eligible",
                "w1",
                "w2",
                "w3",
                "height",
                "t1",
                "t2",
                "t3",
                "core",
                *METRICS,
            ],
        ).to_csv(HERE / "narrow_starts.csv", index=False)
    pd.concat(fronts_out).to_csv(HERE / f"{prefix}fronts.csv", index=False)
    pd.DataFrame(
        history,
        columns=[
            "arm",
            "seed",
            "generation",
            "new",
            "front_size",
            "er_best",
            "il_best",
            "target_best",
        ],
    ).to_csv(HERE / f"{prefix}history.csv", index=False)
    detail.to_csv(HERE / f"{prefix}mode_band.csv", index=False)
    (HERE / f"{prefix}choices.json").write_text(
        json.dumps({k: d.as_json() for k, d in chosen.items()}, indent=2) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--pilot",
        action="store_true",
        help="short check using only available cases, no exports",
    )
    cli.add_argument(
        "--narrow", action="store_true", help="use the paired-width library"
    )
    opts = cli.parse_args()
    pilot = opts.pilot
    grid = NARROW if opts.narrow else CORES
    available = (
        [c for c in CASES if cache_file(gaps(c), grid).exists()] if pilot else CASES
    )
    require(any(q[:2] == ("same", 0) for q in available), "need a nominal case")
    run(available, pilot, grid)
