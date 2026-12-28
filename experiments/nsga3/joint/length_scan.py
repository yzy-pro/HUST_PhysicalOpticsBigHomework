"""Retune only the innermost mirrored stair length of P, reusing both MODE grids."""

import argparse
from itertools import product

import numpy as np
import pandas as pd

from checks import require
from geometry import HERE, device
from optimize import METRICS, evaluate
from sections import validate
from shortlist import score
from tolerance import WAVES, audit, calculate, conditions, filename, read_sweep

LIBRARIES = {4: ["P", "Q", "E", "B", "R", "S135"], 2: ["P", "Q", "E"]}
LENGTHS = np.arange(400, 3001, 20)


def scan(step, names):
    ds = [device(k) for k in names]
    stairs = sorted({s for d in ds for s in d.stairs})
    cores = sorted({(d.left, d.right) for d in ds})
    links, beta, nominal = [], [], []
    for offsets, wl in product(conditions(step), WAVES):
        pt = (*offsets, wl)
        with np.load(filename(names, step, pt)) as f:
            validate(f, pt, stairs, cores, step)
            n = f["n"]
            links.append(f["links"])
            beta.append(-2 * np.pi * (n[:, 0] - n[:, 1]) / wl)
            nominal.append(offsets == (0, 50, 50))
    p = ds[0]
    families = np.array([[1 + stairs.index(t) for t in p.stairs]])
    centers = np.array([1 + len(stairs) + cores.index((p.left, p.right))])
    x = np.array(
        [
            [0, 0, p.steps[0] // 20, p.steps[1] // 20, t // 20, p.core // 20]
            for t in LENGTHS
        ]
    )
    y = evaluate(
        x, np.stack(links), np.stack(beta), np.array(nominal), families, centers
    )
    return pd.DataFrame(y, columns=METRICS).assign(mesh=step, t3_nm=LENGTHS)


def save(name, frame):
    path = HERE / name
    if not path.exists():
        frame.to_csv(path, index=False)
    pd.testing.assert_frame_equal(frame, pd.read_csv(path), rtol=1e-9, atol=1e-10)


def check():
    frame = pd.read_csv(HERE / "length_scan.csv")
    require(
        len(frame) == 2 * len(LENGTHS)
        and set(zip(frame.mesh, frame.t3_nm)) == set(product(LIBRARIES, LENGTHS)),
        "length coverage",
    )
    d = frame.groupby("t3_nm").agg(
        er=("min_er", "min"),
        il=("max_il", "max"),
        nominal=("nom_er", "min"),
        target=("min_target", "min"),
    )
    eligible = d[(d.nominal >= 30) & (d.il <= 0.4)].sort_values(
        ["er", "il", "target"], ascending=[False, True, False]
    )
    require(
        len(eligible) > 0 and eligible.index[0] == device("H").steps[-1],
        "unexpected choice",
    )
    print(eligible.head(5).round(6))
    for step, names in LIBRARIES.items():
        for key, keys in [("P", names), ("H", ["H"])]:
            data, s = read_sweep(keys, step)
            row = frame[(frame.mesh == step) & (frame.t3_nm == device(key).steps[-1])]
            np.testing.assert_allclose(
                score(data[data.design == key]), row[METRICS].iloc[0], atol=1e-8, rtol=0
            )
            sub = s[s.design == key]
            print(
                key,
                "d",
                step,
                len(sub),
                "cases",
                (sub.basic == 6).sum(),
                "basic",
                (sub.strict == 6).sum(),
                "strict",
                sub.min_er_db.min(),
                sub.max_il_db.max(),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--from-cache", action="store_true")
    if cli.parse_args().from_cache:
        rows = []
        for mesh, library in LIBRARIES.items():
            rows.append(scan(mesh, library))
            data = calculate(["H"], mesh, library_names=library)
            summary = audit(data, ["H"], mesh)
            save(f"tolerance_H_d{mesh}.csv", data)
            save(f"tolerance_H_d{mesh}_summary.csv", summary)
        save("length_scan.csv", pd.concat(rows, ignore_index=True))
    check()
