"""Cross-check Wang 2015 inputs and derived targets; not an EM simulation."""

import math
from pathlib import Path
import tomllib


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "wang2015.toml"


def main():
    with CONFIG.open("rb") as stream:
        cfg = tomllib.load(stream)
    p, t, plan = cfg["paper"], cfg["targets"], cfg["plan"]
    mode, fdtd, opt = plan["mode"], plan["fdtd"], plan["optimization"]
    length, wavelength = p["rotation_length_nm"], p["wavelength_nm"]
    w, ts = p["wire_side_nm"], p["vertical_slot_thickness_nm"]
    lo, hi = t["common_band_nm"]
    start, stop = t["c_band_nm"]
    sweep = opt["coarse_wavelengths_nm"]
    checks = {
        "baseline slots": ts == p["horizontal_slot_thickness_nm"],
        "Fig. 3 symmetry point": w in mode["fig3_h1_nm"],
        "Fig. 4 anchors": w in mode["fig4_wire_side_nm"]
        and {ts, t["short_slot_nm"]}.issubset(mode["fig4_equal_slots_nm"]),
        "Fig. 5 peak": length in fdtd["fig5_lengths_nm"],
        "Fig. 6 geometry": max(fdtd["fig6_width_error_nm"]) < ts
        and min(fdtd["fig6_width_error_nm"]) > -w,
        "Fig. 7 crossings": fdtd["fig7_band_nm"][0] < lo < start < wavelength
        < stop < hi < fdtd["fig7_band_nm"][1],
        "Fig. 8 sections": fdtd["fig8_z_nm"] == [0, length / 2, length],
        "angle control": w in fdtd["angle_study_h1_nm"],
        "optimization control": length in opt["length_candidates_nm"]
        and sweep == sorted(set(sweep)) and (sweep[0], sweep[-1]) == (start, stop),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(", ".join(failed))

    # At the half-beat point the two orthogonal amplitudes have phase gap pi.
    delta_n = wavelength / (2 * length)
    phase_tolerance = math.atan(10 ** (-t["er_threshold_db"] / 20))
    half_width = length * 2 * phase_tolerance / math.pi
    print(f"{len(checks)} consistency checks passed; analytical values only")
    print(f"Span = {2*w+ts} nm; inferred |delta n| = {delta_n:.8f}; BW = {hi-lo} nm")
    print(f"Ideal ER threshold: L = ({length-half_width:.2f}, {length+half_width:.2f}) nm")
    print(f"Ideal angle tolerance at L_pi: +/-{math.degrees(phase_tolerance)/2:.4f} deg")
    for direction, er, il in zip(("TE->TM", "TM->TE"), t["er_db"], t["il_db"], strict=True):
        pce = 1 / (1 + 10 ** (-er / 10))
        print(f"{direction}: PCE = {pce:.5%}, Po/Pi = {10**(-il/10):.5%}")


if __name__ == "__main__":
    main()
