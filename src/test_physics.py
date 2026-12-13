"""Short regression tests, independent of saved simulation data."""

import unittest

import numpy as np
from scipy.sparse.linalg import eigsh

from graphics import CONFIG
from theory import pce
from yee import geometry, operator, solve


class Checks(unittest.TestCase):
    def test_two_modes(self):
        np.testing.assert_allclose(
            pce([0, 15, 30, 45, 60, 75, 90], 1),
            [0, 0.25, 0.75, 1, 0.75, 0.25, 0],
            atol=1e-14,
        )
        np.testing.assert_allclose(
            pce(45, [0, 0.5, 1, 1.5, 2]), [0, 0.5, 1, 0.5, 0], atol=1e-14
        )

    def test_silicon_area(self):
        p = CONFIG["paper"]
        for port in (False, True):
            x, y, n = geometry(p, 6, 3000, port=port)
            area = np.outer(np.diff(y), np.diff(x))
            self.assertAlmostEqual(area[n == p["n_si"]].sum(), (3 + port) * 180**2)

    def test_homogeneous_pec(self):
        # TE10 and TE01 of an empty conducting box filled with uniform dielectric.
        wl, index = 1550, 1.8
        x, y = np.linspace(0, 2000, 41), np.linspace(0, 1500, 31)
        mat = operator(x, y, np.full((30, 40), index**2), wl)
        self.assertLess(np.max(np.abs((mat - mat.T).data), initial=0), 1e-12)
        neff2 = eigsh(mat, k=2, which="LA", return_eigenvectors=False)
        analytical = index**2 - (wl / (2 * np.array([1500, 2000]))) ** 2
        np.testing.assert_allclose(np.sort(neff2), analytical, atol=0.0003)

    def test_rotation_and_degeneracy(self):
        p = CONFIG["paper"]
        s = solve(p, 10)
        np.testing.assert_allclose(s.angles()[0], [45, 45], atol=1e-5)
        self.assertTrue(18 < s.half_beat_um < 20)
        port = solve(p, 10, port=True)
        self.assertLess(np.ptp(port.neff), 1e-7)


if __name__ == "__main__":
    unittest.main()
