"""Common shocks, protected control and replay separation."""

from collections import Counter
from unittest import TestCase

import numpy as np

from benchmarks import flight254
from benchmarks.flight246 import Measured
from benchmarks.flight255 import ARMS, cases, designs
from experiments.flight255 import make
from namp.deadline_review import adjustment, shortlist, utility
from scenarios.flight255 import DeadlineFlight


class Flight255Test(TestCase):
    def test_strata(self):
        old = {r[2] for j in range(8) for r in flight254.cases(j)}
        rows = []
        for j in range(8):
            for name, _, s, t, arms in cases(j):
                self.assertNotIn(s, old)
                self.assertEqual((s - 1) % 2, j % 2)
                self.assertCountEqual(arms, ARMS)
                rows.append((name, s, t))
        self.assertEqual(len(set(rows)), 960)
        self.assertEqual(set(Counter(s for _, s, _ in rows).values()), {4})

    def test_eligibility(self):
        rows = [[3], [5], [6]]
        self.assertEqual(shortlist(rows, [0, -0.01, -0.15], 0, [1, 2, 3], 6), [0, 2])
        self.assertFalse(shortlist(rows, [0, -0.01, -0.2], 0, [1, 2, 3], 6))
        self.assertFalse(shortlist(rows, [0, 0, 0], 0, [1, 1, 1], 6))
        self.assertGreater(utility(1, 2, 0.2), utility(1, 0, 0.2))
        self.assertGreater(utility(1, 0, 0.2), utility(0, 0, 1.0))
        self.assertLess(adjustment([[1, 0, 0.2], [-1, 4, 0]]), utility(1, 0, 0.2))

    def test_antithetic_and_causal(self):
        e = dict(designs())["ar-1"](292101, "forward")
        g = DeadlineFlight(e)
        g.observe(e.s, None)
        for i in range(3):
            values = g.stresses(e.s, 16 - i)
            np.testing.assert_allclose(values.mean(axis=0), g.means(16 - i), atol=1.0e-14)
            e.resample_future(i + 255)
            np.testing.assert_array_equal(values, g.stresses(e.s, 16 - i))
            g.observe(e.s, e.s - 0.18)
        self.assertGreater(g.rho, 0.0)

    def test_full_decision_no_future_leak(self):
        traces = []
        for arm, wind in (("Budget", None), ("R255", None), ("R255", 3477)):
            e = dict(designs())["ar-1"](292101, "forward")
            if wind:
                e.resample_future(wind)
            p = make(e.seed, e, arm, Measured)
            e.call_budget = 512
            p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
            e.begin()
            d = p.plan()
            self.assertEqual(e.steps, 0)
            self.assertLessEqual(e.calls - e.start_calls, 512)
            self.assertEqual(len(d.passes), 3)
            self.assertTrue(d.credits and all(c.matrix.shape[1] == 15 for c in d.credits))
            self.assertTrue(p.coarse)
            q = p.audit["ready"]
            z = p.audit.get("stress_pair")
            traces.append((q, z, e.calls, d.action))
            if arm == "R255":
                self.assertEqual(z["initial"], q["choice"])
                self.assertEqual(z["reason"], "tested")
                self.assertEqual(len(z["tests"]), 2)
                self.assertIn(z["calls"], range(1, 65))
            expected = d.verification["expected"].copy()
            p.execute(d)
            np.testing.assert_allclose(e.s[6:9] - expected[6:9], e.wind[0], atol=1.0e-14)
        self.assertEqual(traces[1], traces[2])
        self.assertEqual(traces[0][0], traces[1][0])
        self.assertEqual(traces[1][2] - traces[0][2], traces[1][1]["calls"])
