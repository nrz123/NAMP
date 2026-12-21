import unittest
from types import SimpleNamespace

import numpy as np

from benchmarks import resource178
from benchmarks.clock179 import NAMES, check_time, design
from benchmarks.clock179_controls import recede
from benchmarks.clock179_replay import specs
from experiments.clock179 import NEW, base, clock_limit, mask, rule, same_slot
from namp import regression, search
from namp.coordinates import FineFrame, project
from namp.puct import PUCT
from scenarios.shocks import Buffer


class ClockTest(unittest.TestCase):
    def test_limit(self):
        for h, e in ((1.0, 0), (0.5, 1), (0.25, 2)):
            self.assertEqual(clock_limit(FineFrame((1, 1, h), (0, 0, 0))), e)
        with self.assertRaises(AssertionError):
            clock_limit(FineFrame((1, 1, 0.3), (0, 0, 0)))

    def test_tick_alias(self):
        axis = (0, 0, 0)
        points = [(0, 0, t * 4) for t in range(25)]
        for exp in [1, 2, 3]:
            dest = [project(p, axis, (0, 0, exp)) for p in points]
            self.assertEqual(len(set(dest)), 25 if exp < 3 else 13)

    def test_reserve(self):
        m = mask([1, 1, 0], [[2, 2, 0], [1, 1, 0], [0, 0, 1]], 1, 0)
        self.assertEqual(m.tolist(), [False, True, False])
        check_time([[[1, 1, 1], [1, 1, 2], [2, 1, 2]]], 2)
        with self.assertRaises(AssertionError):
            check_time([[[0, 0, 3]]], 2)

    def test_search_possible(self):
        p = SimpleNamespace(c=base.CFG, d=3, successful_directions=[])
        for cap in (0, 1, 2):
            states = {(0, 0, 0)}
            for level in range(3):
                new = set()
                for state in states:
                    x = np.array(state)
                    choices = search.candidates(p, x)
                    valid = mask(state, choices, level, cap)
                    self.assertTrue(valid.any())
                    new.update(tuple(x + d) for d in choices[valid])
                states = new
                self.assertTrue(all(x[2] <= cap for x in states))

    def test_transfer(self):
        p = SimpleNamespace(lower=SimpleNamespace(points=[(0, 0, 4), (1, 1, 4), (0, 0, 8)]))
        r = SimpleNamespace(inferred=False, action=("abstract", 0))
        self.assertTrue(same_slot(p, 1, r))
        self.assertFalse(same_slot(p, 2, r))
        with rule("E") as stats:
            self.assertEqual(regression._match(p, None, 2, r, 1), (None, 0.0))
            self.assertEqual(stats["blocked_transfer"], 1)

    def test_restore(self):
        old = (search.choose_direction, regression._match, PUCT.rank)
        with self.assertRaises(ValueError), rule("D"):
            raise ValueError
        self.assertEqual(old, (search.choose_direction, regression._match, PUCT.rank))
        original = resource178.ARMS
        with design(NEW):
            self.assertEqual(resource178.ARMS, NAMES)
            self.assertEqual(set(resource178.LIMITS.values()), {(4, 4, 4)})
        self.assertEqual(resource178.ARMS, original)

    def test_recede_full_layers(self):
        e = Buffer(179101)
        before = e.s.copy()
        for cap in (5, 29, 30, 500, 4000):
            start = e.calls
            j, depth, paid = recede(e, cap)
            self.assertTrue(0 <= j < 5 and paid <= cap)
            self.assertEqual(paid, e.calls - start)
            if cap < 30:
                self.assertEqual((depth, paid), (1, 5))
            if cap == 30:
                self.assertEqual((depth, paid), (2, 30))
            np.testing.assert_array_equal(e.s, before)
        self.assertEqual(e.steps, 0)

    def test_no_future_shock(self):
        a, b = Buffer(179102), Buffer(179102)
        a.noise[:] = 1
        b.noise[:] = -1
        self.assertEqual(recede(a, 500), recede(b, 500))

    def test_one_step_witness(self):
        from unittest.mock import patch

        from benchmarks.clock179_timing import recover

        r = dict(
            case=1, stream="a", step=1, cmd=0, reference=1, cap=20, used=5, hit=0, control_hit=1
        )
        env = SimpleNamespace(noise=[0], s=[0, 0, 0], limit=1, event=lambda _: False)
        with patch("benchmarks.clock179_timing.viable", return_value={(0, 0, 0): (1,)}):
            result = recover([r], env)[0]
            self.assertEqual((result["lost"], result["recovered"], result["harmed"]), (1, 1, 0))

    def test_replays(self):
        self.assertEqual(len(set(specs())), 36)
        self.assertEqual(len(NEW), 64)
        self.assertEqual((base.CAP, base.CFG.depth, base.CFG.interp_budget), (4000, 12, 4))
