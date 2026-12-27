"""Verify search summaries and freeze two distinct candidates before FDTD."""

import argparse
import json

import numpy as np
import pandas as pd

from checks import require
from geometry import HERE, Device, device
from optimize import GENERATIONS, METRICS, SEEDS, specs
from sections import CASES, CORES, NARROW, gaps

KEY = ["dh", "gx", "gy", "lambda_nm", "pol"]
REFERENCES = ("E", "I", "T", "R", "B", "S130", "S135")


def geometry(r):
    n = 1 if r.w2 == 0 else 3
    return Device(
        tuple(int(r[f"w{i + 1}"]) for i in range(n)),
        tuple(int(r[f"t{i + 1}"]) for i in range(n)),
        int(r.height),
        int(r.core),
        int(r.left),
        int(r.right),
    )


def score(d):
    nominal = d[(d.dh == 0) & (d.gx == 50) & (d.gy == 50)]
    return [
        v for x in (d, nominal) for v in (x.er_db.min(), x.il_db.max(), x.target.min())
    ]


def verify(prefix):
    arms = specs(NARROW if prefix else CORES)
    front = pd.read_csv(HERE / f"{prefix}fronts.csv")
    hist = pd.read_csv(HERE / f"{prefix}history.csv")
    data = pd.read_csv(HERE / f"{prefix}mode_band.csv")
    choices = json.loads((HERE / f"{prefix}choices.json").read_text())
    require(set(front.arm) == set(hist.arm) == set(arms), "missing arm")
    require(len(hist) == len(arms) * len(SEEDS) * GENERATIONS, "incomplete history")
    require(set(data.design) == set(REFERENCES).union(choices), "missing evaluation")
    expected = {(*gaps(q), pol) for q in CASES for pol in ("TE", "TM")}
    for name, d in data.groupby("design"):
        require(
            len(d) == 72 and set(d[KEY].itertuples(index=False, name=None)) == expected,
            name,
        )
        total = d.target + d.residual
        require(
            (total <= 1.00001).all() and (d[["target", "residual"]] > 0).all().all(),
            "power",
        )
        np.testing.assert_allclose(d.pce, d.target / total, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            d.er_db, 10 * np.log10(d.target / d.residual), atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(d.il_db, -10 * np.log10(total), atol=1e-9, rtol=0)
    rows = []
    for name, pool in front.groupby("arm"):
        h = hist.loc[hist.arm == name]
        for seed in SEEDS:
            gens = h.loc[h.seed == seed].generation
            np.testing.assert_array_equal(gens, np.arange(1, GENERATIONS + 1))
        require(pool.min_er.is_monotonic_decreasing, "not in ER order")
        vals = pool[["min_er", "max_il", "min_target"]].to_numpy() * [-1, 1, -1]
        for v in vals:
            require(
                not ((vals <= v).all(axis=1) & (vals < v).any(axis=1)).any(),
                "dominated point",
            )
        for _, r in pool.iterrows():
            require(geometry(r).length == r.length, "total length")
        constrained = pool[
            (pool.max_il <= 0.4) & (pool.nom_er >= 30) & (pool.nom_il <= 0.2)
        ]
        for tag, df in ((name, pool), (name + "_guard", constrained)):
            if df.empty:
                require(tag not in choices, tag)
                continue
            r = df.iloc[0]
            require(geometry(r).as_json() == choices[tag], tag)
            x = data[data.design == tag]
            np.testing.assert_allclose(
                score(x), r[METRICS].astype(float), rtol=0, atol=1e-7
            )
            worst = x.loc[x.er_db.idxmin()]
            rows.append([tag, len(df), *score(x), *worst[KEY]])
    for name in REFERENCES:
        rows.append(
            [
                name,
                1,
                *score(data[data.design == name]),
                *data.loc[data[data.design == name].er_db.idxmin(), KEY],
            ]
        )
    df = pd.DataFrame(rows, columns=["name", "count", *METRICS, *KEY])
    print(df.round(6).to_string(index=False))
    return front, data, df


def select(front):
    pool = front[front.max_il <= 0.40].sort_values(
        ["min_er", "max_il", "min_target"], ascending=[False, True, False]
    )
    best = pool.iloc[0]
    guard = pool[(pool.nom_er >= 30) & (pool.nom_il <= 0.20)]
    require(not guard.empty, "no geometry passes nominal guard")
    p = geometry(best)
    q = next(geometry(r) for _, r in guard.iterrows() if geometry(r) != p)
    print("P", p, "Q", q)
    return {"P": p.as_json(), "Q": q.as_json()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base-only", action="store_true")
    cli.add_argument(
        "--freeze",
        action="store_true",
        help="record selection once, never change an existing choice",
    )
    args = cli.parse_args()
    base, refs, _ = verify("")
    if not args.base_only:
        narrow, repeat, _ = verify("narrow_")
        a, b = [
            d[d.design.isin(REFERENCES)]
            .sort_values(["design", *KEY])
            .reset_index(drop=True)
            for d in (refs, repeat)
        ]
        print(
            "max repeated reference difference (ER, IL)",
            (a.er_db - b.er_db).abs().max(),
            (a.il_db - b.il_db).abs().max(),
        )
        pd.testing.assert_frame_equal(a[["design", *KEY]], b[["design", *KEY]])
        full = pd.concat((base, narrow), ignore_index=True)
        chosen = select(full)
        dest = HERE / "selected.json"
        if args.freeze and not dest.exists():
            dest.write_text(json.dumps(chosen, indent=2) + "\n")
        if dest.exists():
            require(json.loads(dest.read_text()) == chosen, "selection changed")
            for key in chosen:
                require(device(key).as_json() == chosen[key], "device mismatch")
