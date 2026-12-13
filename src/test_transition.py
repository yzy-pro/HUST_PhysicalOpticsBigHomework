"""Checks for the forward projection screen and matching FDTD step geometry."""

import unittest

import numpy as np

from lumerical_fdtd import shoulders
from screen_transition import BASE, NM, P, T, combine, metrics, phase, select, transfer
from transition_tolerance import DA, DL, STEPS, WL, aggregate, assess


class TransitionChecks(unittest.TestCase):
    def test_geometry(self):
        gap = P["vertical_slot_thickness_nm"]
        s = P["wire_side_nm"]
        blocks = list(shoulders(BASE, 120))
        self.assertEqual(len(blocks), 2)
        for sign, block in zip([-1, 1], blocks, strict=True):
            self.assertAlmostEqual((block["x"] - block["x_span"] / 2) / NM, gap / 2)
            self.assertAlmostEqual((block["y"] - block["y_span"] / 2) / NM, s + gap)
            self.assertAlmostEqual(
                (block["z"] + sign * block["z_span"] / 2) / NM, sign * BASE / 2
            )
            self.assertAlmostEqual(
                (block["z"] - sign * block["z_span"] / 2) / NM, sign * (BASE / 2 - T)
            )
        for length, side in [(2 * T, 120), (BASE, 0), (BASE, s)]:
            with self.assertRaises(ValueError):
                list(shoulders(length, side))

    def test_uniform_core(self):
        wl = 1550
        n = np.array([1.7 + wl / (2 * BASE), 1.7])
        a = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        folded = transfer(wl, n, n, a, np.eye(2), BASE - 2 * T, T)
        np.testing.assert_allclose(folded, a.T @ phase(n, BASE, wl) @ a, atol=1e-12)
        np.testing.assert_allclose(abs(folded) ** 2, [[0, 1], [1, 0]], atol=1e-12)

    def test_modal_phase_invariance(self):
        n = [1.70, 1.66]
        m = [1.82, 1.79]
        a = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        b = np.array([[0.8, -0.6], [0.6, 0.8]])
        u = np.diag(np.exp(1j * np.array([0.8, 1.7])))
        v = np.diag(np.exp(1j * np.array([0.1, 0.9])))
        x = transfer(1550, n, m, a, b, 17000, T)
        y = transfer(1550, n, m, u.conj().T @ a, v.conj().T @ b @ u, 17000, T)
        np.testing.assert_allclose(x, y, atol=1e-12)

    def test_joint_screen(self):
        def row(width, eta, il):
            return {
                "side_nm": width,
                "core_nm": 16800,
                "total_nm": 16800 + 2 * T,
                "min_pce": eta,
                "max_il_db": il,
            }

        grid1 = [row(90, 0.999, 0.39), row(120, 0.998, 0.35)]
        grid2 = [row(120, 0.995, 0.40), row(90, 0.999, 0.41)]
        worst = combine([grid1, grid2])
        self.assertEqual(select(worst)["side_nm"], 120)
        self.assertEqual(select(worst)["min_pce"], 0.995)
        self.assertFalse(select(worst[:1])["feasible"])
        with self.assertRaises(ValueError):
            combine([grid1, grid2[:1]])

    def test_power_normalization(self):
        matrix = np.sqrt([[0.05, 0.8], [0.75, 0.1]])
        eta, il = metrics(matrix)
        np.testing.assert_allclose(eta, [0.75 / 0.80, 0.80 / 0.90])
        np.testing.assert_allclose(il, -10 * np.log10([0.80, 0.90]))
        for invalid in [matrix * 2, np.zeros_like(matrix)]:
            with self.assertRaises(ValueError):
                metrics(invalid)

    def test_thresholds(self):
        self.assertEqual(assess(100 / 101, 0.40), (False, False))
        self.assertEqual(assess(0.99899, 0.40), (True, False))
        self.assertEqual(assess(0.999, 0.40), (True, True))
        self.assertEqual(assess(1.0, 0.40001), (False, False))

    def test_tolerance_pairs(self):
        data = [
            {
                "da_nm": a,
                "dl_nm": l,
                "step_nm": h,
                "lambda_nm": w,
                "pol": p,
                "pce": 1.0,
                "il_db": 0.2,
            }
            for h in STEPS
            for w in WL
            for p in ("TE", "TM")
            for a in DA
            for l in DL
        ]
        data[0]["pce"] = 0.992
        data[-len(DA) * len(DL)]["il_db"] = 0.38
        rows = aggregate(data)
        self.assertEqual(len(rows), len(DA) * len(DL))
        r = rows[0]
        self.assertEqual(
            (r["pce"], r["pce_pol"], r["pce_step_nm"]), (0.992, "TE", STEPS[0])
        )
        self.assertEqual(
            (r["il_db"], r["il_db_pol"], r["il_db_lambda_nm"]), (0.38, "TM", WL[-1])
        )
        self.assertEqual((r["pass_basic"], r["pass_strict"]), (True, False))
        for incomplete in [data[:-1], data + [data[0]], data[1:] + [data[-1]]]:
            with self.assertRaises(ValueError):
                aggregate(incomplete)
