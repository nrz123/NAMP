"""Entry evidence is local to the current plan and respects half-open boxes."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight240_summary import read
from benchmarks.flight241 import ARMS, SEEDS, STRESS, cases, trace
from namp.domain import Box
from namp.entry_choice import EntryChoice, choose
from scenarios.flight241 import EntryFlight


def box(v):
    lo = (0.0,) * 6 + (v, 0.0, 0.0) + (0.0,) * 3
    return Box(lo, tuple(x + 1 for x in lo), tuple(x + 0.5 for x in lo), 1.0, (1,) * 12)


def state(x, v):
    return [x, 0.0, 0.0, 0.0, 0.0, 0.0, v, 0.0, 0.0, 0.0, 0.0, 0.0]


class EntryTests(TestCase):
    def test_first_exact_arrival_over_exclusive_bound_and_reentry(self):
        p = np.array([state(1.0, 0.1), state(0.9, 1.0), state(0.5, 0.2)])
        total, rate = EntryFlight.entry_support([p], [box(0), box(1)], np.ones(12))
        np.testing.assert_array_equal(total, [1, 1])
        np.testing.assert_array_equal(rate, [0.25, 0.75])

    def test_nearest_endpoint_one_vote_per_route(self):
        paths = [np.array([state(3, 0.1), state(1.5, 1.3)]), np.array([state(0.1, 0.3)])]
        total, rate = EntryFlight.entry_support(paths, [box(0)], np.ones(12))
        self.assertAlmostEqual(total[0], 1 + np.exp(-0.5))
        self.assertAlmostEqual(rate[0], 1.5 / (2 + np.exp(-0.5)))

    def test_fixed_target_never_changes_position(self):
        args = (
            np.array([0.6, 0.59, 0.56]),
            ["a", "a", "b"],
            np.array([2, 2, 4]),
            np.array([0.1, 0.9, 0.95]),
            4,
        )
        self.assertEqual(choose("fixed", *args), (0, 1, False))
        self.assertEqual(choose("support", *args), (0, 2, False))
        self.assertEqual(choose("reach", *args), (0, 2, False))
        self.assertEqual(choose("gate", *args), (0, 2, False))

    def test_empty_evidence_is_neutral(self):
        total, rate = EntryFlight.entry_support([], [box(0), box(1)], np.ones(12))
        args = (np.array([1.0, 2.0]), [1, 2], total, rate, 0)
        self.assertEqual(choose("reach", *args), (1, 1, False))
        self.assertEqual(choose("gate", *args), (1, 1, True))
        self.assertEqual(
            choose("gate", np.array([0]), [1], np.array([1]), np.array([0.25]), 1),
            (0, 0, False),
        )

    def test_cached_samples_start_at_step_three_without_predictions(self):
        s = EntryChoice()
        s.observed = {(1, 2, 3, 4): None}
        s.targets = {(i, i + 1): i + 1 for i in range(4)}
        sim = SimpleNamespace(state=lambda i: [i], env=SimpleNamespace(feat=lambda x: x))
        sample = list(s.samples(SimpleNamespace(plan_root=0, boundary=sim)))[0]
        np.testing.assert_array_equal(sample, [[3], [4]])
        self.assertFalse(EntryChoice().observed)

    def test_log_captures_velocity_at_first_position_after_prefix(self):
        p = np.array([state(0.5, 0), state(0.5, 1), state(0.5, 2), state(0.5, 3)])
        d, t = trace(dict(pool=([], [], []), routes=[(0, False, box(0), p, (0,))]))
        self.assertEqual(len(d), 64)
        self.assertEqual(read({"audit": t})["arrivals"], [[2, 0, 0]])

    def test_design_balanced(self):
        self.assertFalse(set(SEEDS) & set(STRESS))
        seen = []
        for i in range(8):
            for name, _, s, task, order in cases(i):
                self.assertEqual(sorted(order), sorted(ARMS))
                self.assertEqual((s - 1) % 2, i % 2)
                seen.append((name, s, task))
        self.assertEqual(len(set(seen)), 320)
        self.assertEqual(len(seen), 320)
