"""Test modal power analysis with synthetic fields; no CAD or solver required."""

import unittest

import numpy as np

from lum_geometry import NM, wires
from lumerical_fdtd import metrics
from plot_checks import band_samples
from project_modes import inner, normalized
from validate_fdtd import crossing_bounds, reflection_loss, select_points, summarize


class PortChecks(unittest.TestCase):
    def test_positions(self):
        positions = [[w["x"] / NM, w["y"] / NM] for w in wires(50)]
        np.testing.assert_allclose(
            positions, [[-115, 320], [-115, 90], [115, 90], [115, 320]]
        )

    def test_projection(self):
        area = np.ones((2, 2))

        def mode(components):
            return normalized(np.array(components)[:, None, None] * area, area)

        te = mode([1, 0, 0, 1])
        tm = mode([0, 1, -1, 0])
        m = mode([1j, 1j, -1j, 1j])
        self.assertAlmostEqual(inner(te, tm, area), 0)
        self.assertAlmostEqual(inner(m, m, area), 1)
        self.assertAlmostEqual(inner(m, te, area), -1j / np.sqrt(2))
        self.assertAlmostEqual(abs(inner(m, tm, area)) ** 2, 0.5)

    def test_normalization(self):
        def data(power):
            return {
                k: np.array([v])
                for k, v in [
                    ("lambda", 1550 * NM),
                    ("T_forward", power),
                    ("T_backward", -0.01),
                    ("T_total", 0.4),
                ]
            }

        channels = {
            "inplaneTE": data(0.5),
            "inplaneTM": data(0),
            "outplaneTE": data(0.01),
            "outplaneTM": data(0.39),
        }
        m = metrics(channels, "TE")[0]
        for key, val in [
            ("pce", 0.975),
            ("target", 0.78),
            ("er_db", 10 * np.log10(39)),
            ("il_db", -10 * np.log10(0.8)),
            ("reflected", 0.04),
        ]:
            self.assertAlmostEqual(m[key], val)
        with self.assertRaises(ValueError):
            metrics(channels, "TM")

    def test_worst_pair(self):
        wl = np.arange(1530, 1570, 5)
        te = np.zeros(
            len(wl),
            dtype=[
                ("lambda_nm", float),
                ("pce", float),
                ("il_db", float),
                ("er_db", float),
                ("reflected", float),
            ],
        )
        te["lambda_nm"] = wl
        te["pce"] = 0.999
        te["il_db"] = 0.39
        te["er_db"] = 30
        tm = te.copy()
        tm["pce"][0] = 0.995
        te["il_db"][-1] = 0.40
        check = summarize([te, tm])
        self.assertTrue(check["il_ok"])
        self.assertEqual((check["pce_input"], check["pce_nm"]), ("TM", 1530))
        self.assertEqual((check["il_db_input"], check["il_db_nm"]), ("TE", 1565))
        te["il_db"][-1] = 0.401
        self.assertFalse(summarize([te, tm])["il_ok"])
        with self.assertRaises(ValueError):
            summarize([te])
        with self.assertRaises(ValueError):
            select_points(wl, [1531])
        with self.assertRaises(ValueError):
            select_points(np.append(wl, 1530), [1530])

    def test_reflected_modes(self):
        np.testing.assert_allclose(reflection_loss([0, 0.5]), [0, 10 * np.log10(2)])
        for r in [-0.1, 1, np.nan]:
            with self.assertRaises(ValueError):
                reflection_loss(r)

    def test_band_crossings(self):
        wl = np.arange(1530, 1570, 5)
        er = np.full((2, len(wl)), 25.0)
        self.assertEqual(crossing_bounds(wl, er, 20, 1550), (None, None))
        er[0, 2] = 15
        er[1, 6] = 20
        self.assertEqual(crossing_bounds(wl, er, 20, 1550), (1542.5, 1560))
        er[1, 4] = 20
        self.assertIsNone(crossing_bounds(wl, er, 20, 1550))

    def test_common_band(self):
        wl = np.arange(1530, 1580, 5)
        er = np.full((2, len(wl)), 25.0)
        er[0, 2] = 20
        er[1, 7] = 19.5
        self.assertEqual(band_samples(wl, er, 20, 1550), (1545, 1560))
        self.assertIsNone(band_samples(wl, er, 20, 1540))


if __name__ == "__main__":
    unittest.main()
