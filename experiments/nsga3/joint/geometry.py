"""Fabrication assumptions and exact mirrored z extents for the joint study."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from checks import require

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
# Each name represents (upper film thickness error, lateral gap, interlayer gap), in nm.
ERRORS = {
    "N": (0, 50, 50),
    "V": (-2, 50, 52),
    "X": (2, 52, 50),
    "V1": (-1, 50, 51),
    "X1": (1, 51, 50),
    "VV": (-2, 52, 52),
    "XX": (2, 52, 52),
}


@dataclass(frozen=True)
class Device:
    widths: tuple[int, ...]
    steps: tuple[int, ...]
    height: int
    core: int
    left: int = 180
    right: int = 180

    def __post_init__(self):
        require(len(self.steps) == len(self.widths) in (1, 3), "step count")
        if len(self.steps) == 3:
            require(
                all(i - j >= 25 for i, j in zip((180,) + self.widths, self.widths)),
                "width order",
            )
            require(
                min(self.widths) >= 80 and self.height in (180, self.widths[0]),
                "etch height",
            )
        else:
            require(
                self.widths[0] == self.height and 120 <= self.height <= 160,
                "square shoulder",
            )
        require(
            all(400 <= t <= 3000 and t % 20 == 0 for t in self.steps), "step length"
        )
        require(
            9000 <= self.core and self.core % 20 == 0 and self.length <= 22000, "length"
        )
        require(
            180 <= min(self.left, self.right) <= max(self.left, self.right) <= 230,
            "core widths",
        )

    @property
    def length(self):
        return self.core + 2 * sum(self.steps)

    def as_json(self):
        return json.loads(json.dumps(asdict(self)))

    @property
    def stairs(self):
        return [(w, self.height) for w in self.widths]

    def edges(self):
        edge = self.length / 2
        yield edge
        for t in self.steps:
            edge -= t
            yield edge
        require(edge == self.core / 2, "central interface")

    def boxes(self, error):
        """Every Si box in nm, as x min/max, y min/max, z min/max."""
        dh, gx, gy = error
        side = self.length / 2
        outer = side + 4400
        center = self.core / 2
        x, y, top = gx / 2, 180 + gy, 360 + gy + dh
        boxes = {"wire2": (-x - 180, -x, 0, 180, -outer, outer)}
        for name, width, lo, hi, y0, y1 in [
            ("wire1", self.left, -x - self.left, -x, y, top),
            ("wire3", self.right, x, x + self.right, 0, 180),
        ]:
            half = center if width != 180 else outer
            boxes[name] = (lo, hi, y0, y1, -half, half)
        edges = list(self.edges())
        for sign, end in [(-1, "in"), (1, "out")]:

            def extent(a, b, sign=sign):
                return sorted([sign * a, sign * b])

            boxes["wire4_" + end] = (x, x + 180, y, top, *extent(side, outer))
            if self.left != 180:
                boxes["wire1_" + end] = (-x - 180, -x, y, top, *extent(center, outer))
            if self.right != 180:
                boxes["wire3_" + end] = (x, x + 180, 0, 180, *extent(center, outer))
            for i, w in enumerate(self.widths):
                boxes[f"step_{end}_{i}"] = (
                    x,
                    x + w,
                    y,
                    y + self.height + dh,
                    *extent(edges[i + 1], edges[i]),
                )
        return boxes


def device(key):
    if key in ("B", "R"):
        d = json.loads((BASE / f"{key}.json").read_text())
        return Device(
            tuple(d["widths"]),
            tuple(d["steps"]),
            180,
            d["core"],
            180 + d["dx1"],
            180 + d["dx3"],
        )
    if key in ("S130", "S135"):
        a = int(key[1:])
        return Device((a,), (1500,), a, {130: 16500, 135: 16700}[a])
    if key in ("E", "I", "T"):
        name = {"E": "min_er", "I": "max_il", "T": "min_target"}[key]
        r = pd.read_csv(BASE / "robust_extremes.csv").set_index("objective").loc[name]
        return Device(
            tuple(map(int, r.iloc[:3])),
            tuple(map(int, r.iloc[3:6])),
            180,
            int(r.core),
            int(r.width),
        )
    cfg = json.loads((HERE / "selected.json").read_text())[key]
    return Device(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()})
