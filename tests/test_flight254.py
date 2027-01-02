"""Paired coarse proposals, saturated controls, ledger and budget checks."""

from collections import Counter
from unittest import TestCase

import numpy as np

from benchmarks import flight253
from benchmarks.flight246 import Measured
from benchmarks.flight254 import ARMS, cases, designs
from experiments.flight254 import make
from namp.advance_review import as_program, proposal, reserve, votes
from namp.deadline import guarded_recovery
from namp.rolling_recovery import Program


class Flight254Test(TestCase):
    def test_strata(self):
        old = {r[2] for j in range(8) for r in flight253.cases(j)}
        rows = []
        for j in range(8):
            for name, _, s, t, arms in cases(j):
                self.assertNotIn(s, old)
                self.assertEqual((s - 1) % 2, j % 2)
                self.assertCountEqual(arms, ARMS)
                rows.append((name, s, t))
        self.assertEqual(len(set(rows)), 960)
        self.assertEqual(set(Counter(s for _, s, _ in rows).values()), {4})

    def test_directions_and_reserve(self):
        self.assertEqual(votes(0, 0.1, []), (1, 1))
        self.assertEqual(votes(0, 0.1, [[0, -1, 0.1], [1, 1, 0.095]]), (1, 1))
        self.assertEqual(votes(0, 0.1, [[0, -1, 0.1], [1, 1, -0.2]]), (1, -1))
        self.assertEqual(votes(0, 0.1, [[1, 1, -0.2], [0, -1, 0.1]]), (1, -1))
        self.assertEqual(reserve(2, 15, 12, True) - reserve(2, 15, 12, False), 12)
        self.assertGreater(reserve(2, 15, 12, False), reserve(1, 15, 12, False))

    def test_program(self):
        e = dict(designs())["ar-1"](292101, "forward")
        p = make(e.seed, e, "R254", Measured)
        for f in guarded_recovery(16, (-1, 1)):
            for j in range(16):
                self.assertEqual(
                    f.action(p.guidance, e.s, j), as_program(f).action(p.guidance, e.s, j)
                )
        f = Program((1.95,) * 16, 1)
        self.assertEqual(proposal(f, 1).lateral[0], 2.0)
        self.assertAlmostEqual(proposal(f, -1).lateral[0], 1.6)
        self.assertEqual(f.lateral[0], 1.95)

    def test_guided_joint_plan_and_replay(self):
        traces = []
        for arm, wind in (("R254", None), ("R254", 4512), ("Geom", None)):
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
            a = p.audit["advance"]
            self.assertEqual(a["mode"], "tested")
            self.assertEqual(a["sign"], a["guided"] if arm == "R254" else a["default"])
            self.assertTrue(0 < a["calls"] <= 16)
            self.assertTrue(all(i in p.audit["access"][0] for i, *_ in a["values"]))
            self.assertTrue(all(len(x) > 0 for x in p.audit["discovery"]["levels"]))
            traces.append((a, d.action, e.calls))
            before = d.verification["expected"].copy()
            p.execute(d)
            np.testing.assert_allclose(e.s[6:9] - before[6:9], e.wind[0], atol=1.0e-14)
        self.assertEqual(traces[0], traces[1])
        for k in ("parent", "side", "values", "guided", "default"):
            self.assertEqual(traces[0][0][k], traces[2][0][k])
        self.assertNotEqual(traces[0][0]["sign"], traces[2][0]["sign"])
