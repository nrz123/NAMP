"""Escalation, regional ranking and structural reuse of the joint flight graph."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight238 import courses
from benchmarks.flight238_holdout import Exact
from benchmarks.flight241 import SEEDS as PREV
from benchmarks.flight241 import STRESS as PRIOR
from benchmarks.flight242 import ARMS, SEEDS, STRESS, cases, trace
from experiments.flight242 import make
from namp.early_review import IncrementalReview, coarse_priority
from namp.rolling_faces import Evidence
from scenarios.flight242 import WarningFlight


class EarlyTests(TestCase):
    def test_matched_new_starts(self):
        seen = []
        self.assertFalse(set(SEEDS) & set(STRESS))
        self.assertFalse(set((*SEEDS, *STRESS)) & set((*PREV, *PRIOR)))
        for i in range(8):
            for name, _, seed, task, arms in cases(i):
                self.assertEqual(set(arms), set(ARMS))
                self.assertEqual(len(arms), len(ARMS))
                self.assertEqual((seed - 1) % 2, i % 2)
                seen.append((name, seed, task))
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(len(seen), 320)

    def test_no_future_information(self):
        env = dict(courses())["gust-1"](251104, "forward")
        g = WarningFlight(env)
        g.posts = ((1.0, 0.0),)
        g.post_radius = 0.46
        x = np.zeros(12)
        x[0] = 0.43
        path = [x] * 5
        a = g.risk(path, x, x)
        env.wind[:] = 100
        self.assertEqual(a, g.risk(path, x, x))
        y = x.copy()
        y[6] = 0.6
        b = g.risk(path, x, y)
        self.assertGreater(a[0], 0)
        self.assertLess(b[0], 0)
        self.assertEqual(b[1], 5)

    def test_coarse_value_influences_priority_locally(self):
        boxes = [SimpleNamespace(lo=[i], hi=[i + 1]) for i in (0, 10)]
        x = [[0.5], [10.5], [100.0]]
        a = coarse_priority(x, boxes, [1, -1], [1.0])
        b = coarse_priority(x, boxes, [-1, 1], [1.0])
        self.assertEqual(a.argmax(), 0)
        self.assertEqual(b.argmax(), 1)
        self.assertEqual(a[2], 0)
        np.testing.assert_array_equal(coarse_priority(x, boxes, [1, 1], [1.0]), 0.0)

    def test_trajectory_scope_and_changed_window(self):
        self.assertIsNot(Evidence().edges, Evidence().edges)
        w = SimpleNamespace(origin=(0.0,), rules=SimpleNamespace(radii=(1.0,)))
        p = SimpleNamespace(window=w)

        def inside():
            check = IncrementalReview()
            check.enclosed = {}
            check.extrema = {0: ([-0.5], [0.8])}
            return check.inside(p, 0)

        self.assertTrue(inside())
        w.origin = (-0.5,)
        self.assertFalse(inside())

    def test_full_planner_incremental_equivalence(self):
        records = []
        for arm in ("R242", "rebuild"):
            seed = 250103
            env = dict(courses())["slot-1"](seed, "still")
            p = make(seed, env, arm, Exact)
            p.fine, p.coarse, p.span = [], [], 0.0
            env.begin()
            d = p.plan()
            self.assertTrue(d.passes and p.coarse and d.credits)
            self.assertEqual(p.metrics["appended_points"] > 0, arm == "R242")
            records.append((env.calls, d.action, d.candidates, d.passes, trace(p.audit)))
        self.assertEqual(records[0], records[1])
