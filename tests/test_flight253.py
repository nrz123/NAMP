"""Duration, action credit, disjoint starts and nonanticipation."""

from collections import Counter
from unittest import TestCase

import numpy as np

from benchmarks import flight252, flight252_shift
from benchmarks.flight246 import Measured
from benchmarks.flight253 import ARMS, cases, designs
from experiments.flight253 import make
from namp.graph import move
from namp.prefix_review import edge, rank


class Flight253Test(TestCase):
    def test_strata(self):
        old = {
            s
            for f in (flight252, flight252_shift)
            for j in range(8)
            for _, _, s, _, _ in f.cases(j)
        }
        starts = []
        for j in range(8):
            for name, _, s, t, arms in cases(j):
                self.assertNotIn(s, old)
                self.assertEqual((s - 1) % 2, j % 2)
                self.assertCountEqual(arms, ARMS)
                starts.append((name, s, t))
        self.assertEqual(len(set(starts)), 960)
        self.assertEqual(set(Counter(s for _, s, _ in starts).values()), {4})

    def test_law(self):
        src, dst = (0, 0), (3, -1)
        row = edge(src, dst, 4, 0.6, 5, 0.95)
        self.assertEqual(row.prob, {(move(src, dst), 5): 1.0})
        self.assertEqual(row.coefficient, {move(src, dst): 0.95**5})
        self.assertFalse(row.anchors)
        with self.assertRaises(ValueError):
            edge(src, src, 1, 0.6, 3, 0.95)
        with self.assertRaises(ValueError):
            edge(src, dst, 1, 0.6, 1, 0.95)

    def test_direct_credit(self):
        self.assertEqual(rank([[3, 0.1, 0, 0], [4, 0.09, 0, 0.2]])[:2], (0, 1))
        self.assertEqual(rank([[3, 0.1, 0, 0], [4, -0.08, 0, 1]])[:2], (0, 0))

    def test_physical_prefix(self):
        records = []
        for alternate in (False, True):
            e = dict(designs())["ar-1"](292101, "forward")
            if alternate:
                e.resample_future(713)
            p = make(e.seed, e, "R253", Measured)
            ledger = p.updates_factory()
            p.updates_factory = lambda bank=ledger: bank
            p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
            e.begin()
            d = p.plan()
            self.assertEqual(e.steps, 0)
            self.assertTrue(d.credits and all(c.matrix.shape[1] == 15 for c in d.credits))
            self.assertGreaterEqual(len(d.passes), 3)
            z = p.audit["ready"]
            j = z["rows"][z["choice"]][0]
            self.assertEqual(d.action, ledger.samples_bank[j].path[0])
            self.assertGreater(p.span2, 0.0)
            self.assertTrue(any(p.audit["access"]))
            records.append((p.audit["options"], p.audit["access"], z, d.action, e.calls))
            for i, n, advance in p.audit["options"]:
                sample = ledger.samples_bank[i]
                x = e.s.copy()
                dx, dy, _ = p.guidance.bearing(x)
                for u in sample.path[:n]:
                    x = e.predict_many([x], [u])[0]
                    self.assertEqual(e.event(x), 0)
                    self.assertTrue(p.window.contains(e.feat(x)))
                self.assertAlmostEqual(dx * (x[0] - e.s[0]) + dy * (x[1] - e.s[1]), advance, 7)
            expected = d.verification["expected"].copy()
            p.execute(d)
            np.testing.assert_allclose(e.s[6:9] - expected[6:9], e.wind[0], atol=1e-14)
        self.assertEqual(*records)
