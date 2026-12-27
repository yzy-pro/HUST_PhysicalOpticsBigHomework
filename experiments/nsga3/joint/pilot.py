"""Check the compensating lower-wire width change before full spectral screening."""

from itertools import product

import numpy as np
import pandas as pd

from geometry import HERE
from optimize import FAMILIES, METRICS, decode, direct, evaluate, search, specs
from sections import CACHE, CASES, W, filename, gaps, validate

STAIRS = [(w, 180) for w in W[1:]] + [(a, a) for a in (130, 135, 145, 155)]
CORES = list(product([210, 220, 230], range(145, 181, 5)))


def main():
    links, beta, indices = [], [], []
    for case in CASES[:3]:
        pt = gaps(case)
        with np.load(CACHE / "pilot" / filename(pt).name) as f:
            validate(f, pt, STAIRS, CORES, 4)
            links.append(f["links"])
            indices.append(f["n"])
            beta.append(-2 * np.pi * (f["n"][:, 0] - f["n"][:, 1]) / pt[-1])
    allowed = specs()["flat"][0]
    families = np.zeros((len(FAMILIES), 3), dtype=np.int64)
    for i in allowed:
        families[i] = [1 + STAIRS.index((w, 180)) for w in FAMILIES[i][0]]
    # Search on two opposing error corners only. The nominal point is held out.
    tab = (
        np.array(links),
        np.array(beta),
        np.array([False, False, True]),
        families,
        1 + len(STAIRS) + np.arange(len(CORES)),
    )
    data = []
    for seed in range(2):
        x, _ = search(
            (tab[0][:2], tab[1][:2], tab[2][:2], *tab[3:]),
            seed,
            allowed,
            np.arange(len(CORES)),
            [],
            gens=100,
            cores=CORES,
        )
        best = x[
            np.argmax(evaluate(x, tab[0][:2], tab[1][:2], tab[2][:2], *tab[3:])[:, 0])
        ]
        d = decode(best, CORES)
        for width in range(145, 181, 5):
            v = best.copy()
            v[1] = CORES.index((d.left, width))
            geom = decode(v, CORES)
            score = evaluate(v[None], *tab)[0]
            powers = np.stack(
                [
                    direct(geom, o, n, 1530, STAIRS, CORES)
                    for o, n in zip(links, indices, strict=True)
                ]
            )
            t = powers[:, [1, 0], [0, 1]]
            s = powers[:, [0, 1], [0, 1]]
            er = 10 * np.log10(t / s)
            il = -10 * np.log10(t + s)
            np.testing.assert_allclose(
                score,
                [er.min(), il.max(), t.min(), er[-1].min(), il[-1].max(), t[-1].min()],
                atol=1e-9,
                rtol=0,
            )
            data.append(
                [
                    seed,
                    width == d.right,
                    *d.widths,
                    *d.steps,
                    d.core,
                    d.left,
                    width,
                    er[0].min(),
                    er[1].min(),
                    *score,
                ]
            )
    df = pd.DataFrame(
        data,
        columns=[
            "seed",
            "selected",
            "w1",
            "w2",
            "w3",
            "t1",
            "t2",
            "t3",
            "core",
            "left",
            "right",
            "V_er",
            "X_er",
            *METRICS,
        ],
    )
    df.to_csv(HERE / "pilot.csv", index=False)
    print(df[df.selected | df.right.eq(180)].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
