"""Run a separate robust Pareto search without overwriting the baseline files.

The objective is evaluated over the retained joint thickness/slot-error cases
and both input polarizations.  The search keeps the original three objectives
but writes its own output files so the baseline experiment remains auditable.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import search as nsga


ROOT = Path(__file__).resolve().parent
SEEDS = 4
POPULATION = 144
GENERATIONS = 120
UPPER_LENGTH_INDEX = 150


def run() -> None:
    cases = nsga.CASES
    table = nsga.tables(cases)
    populations = []
    history = []
    for seed in range(SEEDS):
        x, y, h = nsga.run(
            table,
            seed,
            size=POPULATION,
            gens=GENERATIONS,
            upper=UPPER_LENGTH_INDEX,
        )
        populations.append(x)
        history.extend(h)
        print(seed, h[-1], flush=True)

    x = np.unique(np.vstack(populations), axis=0)
    y = nsga.evaluate(x, *table)
    frame = nsga.frame(x, y)
    frame["rank"] = nsga.fronts(y[:, :3] * [-1, 1, -1])
    frame.sort_values(["rank", "min_er"], ascending=[True, False]).to_csv(
        ROOT / "robust_population.csv", index=False
    )
    pd.DataFrame(
        history,
        columns=[
            "seed",
            "generation",
            "new",
            "front_size",
            "er_best",
            "il_best",
            "target_best",
        ],
    ).to_csv(ROOT / "robust_history.csv", index=False)

    front = frame[frame["rank"] == 0].copy()
    front.sort_values("min_er", ascending=False).to_csv(
        ROOT / "robust_pareto.csv", index=False
    )
    extremes = []
    for metric, ascending in [
        ("min_er", False),
        ("max_il", True),
        ("min_target", False),
    ]:
        row = front.sort_values(metric, ascending=ascending).iloc[0]
        extremes.append([metric, *row[nsga.COLS].tolist()])
    pd.DataFrame(extremes, columns=["objective", *nsga.COLS]).to_csv(
        ROOT / "robust_extremes.csv", index=False
    )

    print(f"evaluated unique geometries: {len(frame)}")
    print(f"robust Pareto points: {len(front)}")
    print(front.head(12).round(5).to_string(index=False))


if __name__ == "__main__":
    run()
