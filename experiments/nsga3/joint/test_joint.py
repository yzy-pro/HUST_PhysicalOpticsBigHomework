"""Regression tests with synthetic modal matrices. Commercial software is not required."""

import unittest

import numpy as np
import pandas as pd

from checks import BAND, verify
from geometry import ERRORS, Device, Graded, device
from optimize import (
    CORES,
    FAMILIES,
    STAIRS,
    decode,
    direct,
    encode,
    evaluate,
    indices,
    powers,
    repair,
)


class JointStudy(unittest.TestCase):
    def test_handoff_groups(self):
        from itertools import product

        from archive import KEY, pending
        from propagate import jobs, label

        plan = pd.DataFrame(product("PQHG", "NVX", (15, 12, 10)), columns=KEY)
        self.assertEqual(pending(plan), [])
        initial = plan.query(
            "design in ['P','Q'] and not (design=='Q' and case=='N' and xy==10)"
        )
        tasks = pending(initial)
        self.assertEqual(tasks[0], "Q:N:10")
        names = [label(j) for j in jobs(tasks)]
        self.assertEqual(names[:2], ["Q_N_d10_TE", "Q_N_d10_TM"])
        self.assertEqual(len(names), 38)
        self.assertEqual(len(set(names)), 38)
        self.assertEqual(sum(n.startswith("P_") for n in names), 0)
        for key in "HG":
            self.assertEqual(sum(n.startswith(key + "_") for n in names), 18)

    def test_handoff_api(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import propagate

        # Mock both CAD and propagation. No solver or actual project is opened.
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "Other installation"
            api = root / "api" / "python"
            engine = root / "bin" / "fdtd-engine.exe"
            api.mkdir(parents=True)
            engine.parent.mkdir()
            (api / "lumapi.py").touch()
            engine.touch()
            with (
                patch.object(propagate, "OUTPUT", root / "output"),
                patch.object(propagate, "start") as start,
                patch.object(propagate, "run") as run,
            ):
                propagate.main(["--api", str(api), "Q:N:10"])
                start.assert_called_once_with("FDTD", api)
                self.assertEqual(
                    [(c.args[1]["pol"], *c.args[2:]) for c in run.call_args_list],
                    [("TE", False, engine), ("TM", False, engine)],
                )

    def test_intersection_and_coverage(self):
        from itertools import product

        from checks import POLS
        from compare import check_set, differences, intervals, windows

        self.assertEqual(intervals([]), "none")
        self.assertEqual(
            intervals([1555, 1551, 1552, 1554, 1552, 1557]), "1551-1552,1554-1555,1557"
        )
        designs, cases, grids = ["P", "Q"], ["N", "V", "X"], [15, 12, 10]
        data = pd.DataFrame(
            product(designs, cases, grids, POLS, BAND),
            columns=["design", "case", "xy", "pol", "lambda_nm"],
        )
        data = data.assign(er_db=32.0, il_db=0.4, pce=0.999, target=0.91)
        for bad in (data.iloc[1:], pd.concat([data, data.iloc[[0]]])):
            with self.assertRaises(ValueError):
                check_set(bad, designs, cases, grids)
        # A single TM point at exactly 20 dB breaks the shared range.
        data.loc[
            (data.design == "P")
            & (data.case == "X")
            & (data.xy == 12)
            & (data.pol == "TM")
            & (data.lambda_nm == 1550),
            "er_db",
        ] = 20
        stats = windows(check_set(data, designs, cases, grids))
        row = stats.query("design=='P' and xy=='all' and cases=='NVX'").iloc[0]
        self.assertEqual(row.basic_samples_nm, "1530-1549,1551-1565")
        self.assertEqual(row.basic_nm_count, 35)
        self.assertEqual(row.points, 648)
        pairs = differences(data, ["case", "xy"], "design", "P", "Q")
        r = pairs.query("case=='X' and xy==12 and metric=='er_db'").iloc[0]
        self.assertEqual(
            (r.min_a_minus_b, r.a_smaller, r.peak_pol, r.peak_wl), (-12, 1, "TM", 1550)
        )

    def test_graded_search(self):
        from graded_search import BASE, CODES, PROFILES, decode, encode, merit

        self.assertEqual(len(set(PROFILES)), 6624)
        self.assertEqual(decode(encode(BASE)), BASE)
        for i in range(0, len(CODES), 29):
            x = np.array([*CODES[i], 20, 40, 70, 448])
            np.testing.assert_array_equal(encode(decode(x)), x)
        sample = np.array(
            [[21, 0.26, 0.93, 29, 0.25, 0.94], [20.4, 0.2, 0.94, 31, 0.19, 0.95]]
        )
        self.assertEqual(merit(sample, False).argmax(), 0)
        self.assertEqual(merit(sample, True).argmax(), 1)

    def test_graded_cross_sections(self):
        from dataclasses import replace

        from graded_sections import CORES as pairs
        from graded_sections import POINTS, STAGES

        self.assertEqual(len(set(POINTS)), 36)
        p = device("P")
        d = Graded(**vars(p), left_steps=(190, 205, 230), right_steps=(180, 170, 150))
        for stage, spec in zip(STAGES, d.stairs, strict=True):
            self.assertIn(spec, stage)
        self.assertIn((d.left, d.right), pairs)
        for dh, gx, gy in ERRORS.values():
            boxes = d.boxes((dh, gx, gy))
            # Reconstruct all four Si footprints from z slices, independently of FDE.
            z = [d.length / 2 + 4400, *d.edges()]
            sections = [(180, 180, 180, 180), *d.stairs, (0, 180, d.left, d.right)]
            for k, (w, _, a, b) in enumerate(sections):
                x, y = gx / 2, 180 + gy
                expected = [
                    (-x - a, -x, y, y + 180 + dh),
                    (-x - 180, -x, 0, 180),
                    (x, x + b, 0, 180),
                ]
                if w:
                    expected.append((x, x + w, y, y + 180 + dh))
                lo, hi = z[k + 1] if w else 0, z[k]
                for sign in (-1, 1):
                    for coord in (lo + 1, hi - 1):
                        plane = [
                            v[:4] for v in boxes.values() if v[4] < sign * coord < v[5]
                        ]
                        self.assertCountEqual(plane, expected)
        with self.assertRaises(ValueError):
            replace(d, right_steps=(170, 180, 150))
        with self.assertRaises(ValueError):
            replace(p, core=8960)
        self.assertEqual(replace(d, core=6000).length, 9600)

    def test_compensated_widths(self):
        from sections import NARROW
        from tolerance import conditions

        self.assertEqual(len(NARROW), len(set(NARROW)))
        self.assertEqual(len(set(conditions(4))), 45)
        self.assertEqual(len(set(conditions(2))), 17)
        for left, right in NARROW:
            d = Device((150, 115, 80), (580, 400, 2000), 180, 9200, left, right)
            self.assertEqual(decode(encode(d, NARROW), NARROW), d)
            for error in (ERRORS["V"], ERRORS["X"]):
                x = error[1] / 2
                b = d.boxes(error)
                self.assertEqual(b["wire3"][:2], (x, x + right))
                self.assertEqual(b["wire1"][:2], (-x - left, -x))
                if right != 180:
                    self.assertEqual(b["wire3_in"][:2], (x, x + 180))
                    self.assertEqual(b["wire3_in"][5], b["wire3"][4])
                    self.assertEqual(b["wire3_out"][4], b["wire3"][5])

    def test_layout(self):
        for d in [device(k) for k in ("E", "T", "I", "B", "R", "S130", "S135")] + [
            Device((150, 115, 80), (540, 880, 1040), 150, 11360, 210, 230)
        ]:
            self.assertEqual(decode(encode(d)), d)
            for error in ERRORS.values():
                dh, gx, gy = error
                boxes = d.boxes(error)
                self.assertAlmostEqual(boxes["wire1"][1] + gx, boxes["wire3"][0])
                self.assertEqual(boxes["wire1"][2] - boxes["wire2"][3], gy)
                self.assertEqual(boxes["wire1"][3] - boxes["wire1"][2], 180 + dh)
                for end, sign in [("in", -1), ("out", 1)]:
                    edge = d.length / 2
                    for i, (width, length) in enumerate(
                        zip(d.widths, d.steps, strict=True)
                    ):
                        x, x2, y, y2, lo, hi = boxes[f"step_{end}_{i}"]
                        self.assertEqual(
                            (x, x2 - x, y, y2 - y),
                            (gx / 2, width, 180 + gy, d.height + dh),
                        )
                        self.assertEqual(
                            sorted([sign * lo, sign * hi]), [edge - length, edge]
                        )
                        edge -= length
                    self.assertAlmostEqual(edge, d.core / 2)
                    for name, box in boxes.items():
                        if name.endswith("_in") or name.startswith("step_in"):
                            other = boxes[name.replace("_in", "_out")]
                            self.assertEqual(box, (*other[:4], -other[5], -other[4]))

    def test_projection(self):
        rng = np.random.default_rng(4)
        m = len(STAIRS) + 1
        n = rng.uniform(1.6, 1.8, (m + len(CORES), 2))
        beta = -2 * np.pi * (n[:, 0] - n[:, 1]) / 1550
        links = np.zeros((len(n), m, 2, 2), complex)
        ids = indices()
        for i in range(1, len(n)):
            for j in range(m):
                if (
                    (i < m and j == 0)
                    or i >= m
                    or (i < m and j > 0 and STAIRS[j - 1][0] > STAIRS[i - 1][0])
                ):
                    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
                    links[i, j] = np.linalg.qr(z)[0] * 0.97
        points = rng.integers(-100, 940, size=(len(FAMILIES), 6))
        points[:, 0] = np.arange(len(FAMILIES))
        points[:, 1] %= len(CORES)
        points = repair(points)
        scores = evaluate(points, links[None], beta[None], np.array([True]), *ids)
        for x, score in zip(points, scores, strict=True):
            d = decode(x)
            np.testing.assert_array_equal(x, encode(d))
            p = direct(d, links, n, 1550, STAIRS, CORES)
            alt = np.array(powers(x, links, beta, *ids)).reshape(2, 2).T
            np.testing.assert_allclose(p, alt, atol=1e-12, rtol=0)
            t = p[[1, 0], [0, 1]]
            expected = [
                10 * np.log10((t / p.diagonal()).min()),
                -10 * np.log10(p.sum(axis=0).min()),
                t.min(),
            ]
            np.testing.assert_allclose(score, expected * 2, atol=1e-10, rtol=0)

    def test_bad_port_data(self):
        d = pd.DataFrame(
            {
                "lambda_nm": BAND,
                "incident": 1.0,
                "input_leak": 0.001,
                "reflected": 0.001,
                "target": 0.95,
                "residual": 0.01,
                "net_flux": 0.985,
                "pce": 0.95 / 0.96,
                "il_db": -10 * np.log10(0.96),
                "er_db": 10 * np.log10(95),
                "status": 2,
            }
        )
        for side in ("in", "out"):
            d[side + "planeTE_TE_fraction"] = 0.98
            d[side + "planeTM_TE_fraction"] = 0.02
        verify(d, BAND)
        for col, value in [
            ("status", 1),
            ("reflected", 0.2),
            ("er_db", 30),
            ("pce", 0.999),
            ("incident", -1),
            ("outplaneTM_TE_fraction", 0.45),
            ("lambda_nm", 1550),
        ]:
            with self.assertRaises((ValueError, AssertionError)):
                verify(d.assign(**{col: value}), BAND)


if __name__ == "__main__":
    unittest.main()
