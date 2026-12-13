"""Test modal power analysis with synthetic fields; no CAD or solver required."""

import unittest

import numpy as np

from lum_geometry import NM, wires
from lumerical_fdtd import metrics
from plot_checks import band_samples
from project_modes import inner, normalized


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

    def test_common_band(self):
        wl = np.arange(1530, 1580, 5)
        er = np.full((2, len(wl)), 25.0)
        er[0, 2] = 20
        er[1, 7] = 19.5
        self.assertEqual(band_samples(wl, er, 20, 1550), (1545, 1560))
        self.assertIsNone(band_samples(wl, er, 20, 1540))


if __name__ == "__main__":
    unittest.main()
