"""Common shocks, backup feasibility and frozen base checks."""

from collections import Counter
from unittest import TestCase

import numpy as np

from benchmarks import flight255
from benchmarks.flight246 import Measured
from benchmarks.flight256 import ARMS, cases, designs
from experiments.flight256 import make
from namp.successor_review import eligible, returns, value


class Flight256Test(TestCase):
    def test_strata(self):
        old = {r[2] for j in range(8) for r in flight255.cases(j)}
        rows = []
        for j in range(8):
            for name, _, s, t, arms in cases(j):
                self.assertNotIn(s, old)
                self.assertEqual((s - 1) % 2, j % 2)
                self.assertCountEqual(arms, ARMS)
                rows.append((name, s, t))
        self.assertEqual(len(set(rows)), 960)
        self.assertEqual(set(Counter(s for _, s, _ in rows).values()), {4})

    def test_trigger_and_terminal(self):
        self.assertTrue(eligible(0.23, 3))
        self.assertFalse(eligible(0.24, 2))
        self.assertTrue(eligible(1.0, 1))
        self.assertAlmostEqual(value([-1, 3, 0], [[1, 4, 0.5]]), 0.22)
        self.assertEqual(value([0, 0, 0.1], [[-1, 0, 0.0]]), 0)
        self.assertAlmostEqual(value([1, 4, 0.5], []), 0.23)

    def test_conditional_aggregation(self):
        fail = [-1, 2, 0.0]
        hit = [1, 2, 0.5]
        evidence = [[fail, [hit]], [fail, []], [hit, []], [fail, []]]
        a, b = returns(evidence)
        self.assertAlmostEqual(a, (0.22 - 0.06) / 2)
        self.assertAlmostEqual(b, (0.23 - 0.06) / 2)

    def test_identical_tape_and_backup_cost(self):
        logs = []
        for arm, wind in (("Hold", None), ("R256", None), ("R256", 9876)):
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
            z = p.audit["successor"]
            self.assertEqual(z["mode"], "tested")
            self.assertEqual(len(z["branches"]), 4)
            self.assertEqual(z["initial"], p.audit["ready"]["choice"])
            logs.append((z, e.calls, d.action))
            if arm == "R256":
                self.assertEqual(z["backup"], "compared")
                self.assertGreater(z["extra"], 0)
                self.assertTrue(
                    any(
                        x[0] <= 0 and any(y[0] > 0 for y in tails) for x, tails in z["branches"]
                    )
                )
            expected = d.verification["expected"].copy()
            p.execute(d)
            np.testing.assert_allclose(e.s[6:9] - expected[6:9], e.wind[0], atol=1.0e-14)
        self.assertEqual(logs[1], logs[2])
        self.assertEqual(logs[1][1] - logs[0][1], logs[1][0]["extra"])
        for x, y in zip(logs[0][0]["branches"], logs[1][0]["branches"], strict=True):
            self.assertEqual(x[0], y[0])
            self.assertEqual(x[1], [])
