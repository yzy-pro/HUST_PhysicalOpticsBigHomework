"""C-band phase-only length screening. No interface, radiation or IL model."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from graphics import CONFIG
from sections import OUT, export
from theory import pce
from yee import solve


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    opt = CONFIG["plan"]["optimization"]
    y = CONFIG["plan"]["yee"]
    start, stop = CONFIG["targets"]["c_band_nm"]
    wavelengths = np.arange(start, stop + 1, opt["validation_step_nm"])
    lengths = np.array(opt["length_candidates_nm"])
    rows = []
    stats = []
    for step in [y["sweep_step_nm"], y["check_step_nm"]]:
        for wl in wavelengths:
            settings = dict(CONFIG["paper"], wavelength_nm=int(wl))
            sol = solve(settings, step, y["box_nm"], shift_index=y["shift_index"])
            efficiencies = pce(45, lengths / (1000 * sol.half_beat_um))
            for length, eta in zip(lengths, efficiencies, strict=True):
                rows.append(
                    {
                        "step_nm": step,
                        "lambda_nm": wl,
                        "n1": sol.neff[0],
                        "n2": sol.neff[1],
                        "half_beat_um": sol.half_beat_um,
                        "length_nm": length,
                        "ideal_pce": eta,
                    }
                )
        for length in lengths:
            worst = min(
                (r for r in rows if r["step_nm"] == step and r["length_nm"] == length),
                key=lambda r: r["ideal_pce"],
            )
            stats.append(
                {
                    "step_nm": step,
                    "length_nm": length,
                    "worst_nm": worst["lambda_nm"],
                    "min_ideal_pce": worst["ideal_pce"],
                }
            )
            print(step, length, worst["lambda_nm"], worst["ideal_pce"], flush=True)
    export("phase_screen", rows)
    export("phase_summary", stats)


if __name__ == "__main__":
    main()
