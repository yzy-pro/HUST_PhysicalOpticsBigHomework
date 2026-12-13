"""Cross-slot geometry shared by MODE and FDTD. All lengths outside lumapi are nm."""

import sys
import tomllib
from pathlib import Path

from probe_lumerical import prepare_license

ROOT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((ROOT / "configs/wang2015.toml").read_text(encoding="utf8"))
P = CONFIG["paper"]
API = Path(r"D:\Program Files\ANSYS Inc\v251\Lumerical\api\python")
NM = 1e-9


def start(product, api=API):
    prepare_license()
    sys.path.insert(0, str(api))
    import lumapi

    return getattr(lumapi, product)(hide=True)


def wires(gap):
    side = P["wire_side_nm"]
    assert P["removed_corner"] == "upper_right"
    for i, (sx, sy) in enumerate([(-1, 1), (-1, -1), (1, -1), (1, 1)], 1):
        d = (gap + side) / 2
        yield {
            "name": f"wire{i}",
            "index": P["n_si"],
            "x": sx * d * NM,
            "y": (side + gap / 2 + sy * d) * NM,
            "x_span": side * NM,
            "y_span": side * NM,
        }


def mesh(app, gap, step, width, depth, dz=None):
    app.addmesh(
        name="core_grid",
        x=0.0,
        y=(P["wire_side_nm"] + gap / 2) * NM,
        z=0.0,
        x_span=width * NM,
        y_span=width * NM,
        z_span=depth * NM,
        dx=step * NM,
        dy=step * NM,
    )
    if dz is not None:
        app.set("dz", dz * NM)
