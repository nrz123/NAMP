"""Time pressure, local admission, comparable resources and graded recovery."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight238 import courses
from benchmarks.flight238_holdout import Exact
from benchmarks.flight242 import SEEDS as PREV
from benchmarks.flight242 import STRESS as PRIOR
from benchmarks.flight243 import ARMS, SEEDS, STRESS, cases
from benchmarks.flight243_summary import check_local, check_scores
from experiments.flight243 import make
from namp.timed_review import TimedReview, corrections, exposure
from scenarios.flight243 import TimedFlight


class TimingTests(TestCase):
    def test_matched_seeds(self):
        seen = set()
        self.assertFalse(set(SEEDS) & set(STRESS))
        self.assertFalse(set((*SEEDS, *STRESS)) & set((*PREV, *PRIOR)))
        for i in range(8):
            for name, _, seed, task, arms in cases(i):
                self.assertEqual(sorted(arms), sorted(ARMS))
                self.assertEqual((seed - 1) % 2, i % 2)
                if seed in STRESS:
                    self.assertTrue(name.startswith("gust"))
                self.assertNotIn((name, seed, task), seen)
                seen.add((name, seed, task))
        self.assertEqual(len(seen), 384)

    def test_joint_penalty(self):
        self.assertEqual(exposure(0.31, 0.1, 2, 4), 0)
        self.assertGreater(exposure(0.13, 1, 2, 4), 0)
        self.assertGreater(exposure(0.31, 0.1, 0, 4), exposure(0.31, 0.1, 0, 12))
        self.assertGreater(exposure(0.31, 0.1, 0, 4), exposure(0.31, 0.8, 0, 4))
        for left in range(4, 17):
            opts = list(corrections(left))
            self.assertEqual(len(set(opts)), 5)
            self.assertEqual(sum(f.side for f in opts), 0)
            self.assertTrue(all(f.remaining == left and f.lead for f in opts))

    def test_ranking_before_guard(self):
        p = SimpleNamespace(
            audit={},
            boundary=SimpleNamespace(env=SimpleNamespace(limit=16, steps=11)),
            guidance=SimpleNamespace(margin=lambda s: s),
        )
        slow = SimpleNamespace(path=[1] * 5, clearance=0.25, state=0.2)
        fast = SimpleNamespace(path=[2] * 4, clearance=0.24, state=0.3)
        best = TimedReview().rank_hits(p, [slow, fast], lambda t: 1 if t is slow else 0.97)
        self.assertIs(best, fast)
        self.assertEqual(check_scores(p.audit["timing"], 5)["improved_spare"], 1)

    def test_local_gate_and_accounting(self):
        r = dict(screen_calls="9", full="1")
        local = dict(
            reason="no_hit",
            calls=9,
            decay=0.97,
            accepted=-1,
            routes=[
                [0, 0.2, 0.2, 0, 0.1, [0]],
                [1, 0.11, 0.8, 2, 0.1, [1]],
                [2, 0.3, 1, 1, 0, [2]],
            ],
        )
        self.assertFalse(check_local(r, 6, local, {}))
        local["routes"].append([3, 0.2, 0.4, 1, 0.1, [3]])
        local["accepted"] = 3
        r.update(full="0", screen_hits="1", proposed="1", action="3")
        self.assertTrue(check_local(r, 6, local, {}))
        with self.assertRaises(AssertionError):
            check_local(dict(r, screen_calls="8"), 6, local, {})

    def test_ballistic_trigger_does_not_read_disturbances(self):
        env = dict(courses())["gust-1"](251104, "forward")
        g = TimedFlight(env)
        g.posts = ((1.0, 0.0),)
        state = np.zeros(12)
        self.assertFalse(g.urgent(state))
        state[6] = 2
        self.assertTrue(g.urgent(state))
        env.wind[:] = 1e4
        self.assertTrue(g.urgent(state))

    def test_full_search_and_caps(self):
        seed = 250103
        p = make(seed, dict(courses())["slot-1"](seed, "still"), "R243", Exact)
        env = p.boundary.env
        self.assertEqual((env.call_budget, env.cpu_budget, p.c.depth), (8000, 3.0, 24))
        self.assertEqual(p.C.embed.in_features, 15)
        p.fine, p.coarse, p.span = [], [], 0.0
        env.begin()
        d = p.plan()
        self.assertTrue(d.passes and d.credits and p.coarse)
        self.assertGreater(p.metrics["appended_points"], 0)
        self.assertNotIn("local", p.audit)
        self.assertEqual(p.metrics["full"], 1)
        self.assertIn("regional", p.audit)
