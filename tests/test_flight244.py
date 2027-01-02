"""Shared wind, conservative switching, sample charging and independent designs."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight238 import courses
from benchmarks.flight238_holdout import Exact
from benchmarks.flight243 import SEEDS as PREV
from benchmarks.flight243 import STRESS as PRIOR
from benchmarks.flight244 import ARMS, SEEDS, STRESS, cases
from benchmarks.flight244_summary import validate_probe, validate_wind
from experiments.flight244 import make
from namp.confidence import duel, local_order, local_winner, pair_stats
from namp.distant_routes import stress_samples
from scenarios.flight244 import ConfidenceFlight


class ConfidenceTests(TestCase):
    def test_matched_new_starts(self):
        seen = set()
        self.assertFalse(set(SEEDS) & set(STRESS))
        self.assertFalse(set((*SEEDS, *STRESS)) & set((*PREV, *PRIOR)))
        for i in range(8):
            for scene, _, seed, task, arms in cases(i):
                self.assertEqual(sorted(arms), sorted(ARMS))
                self.assertEqual((seed - 1) % 2, i % 2)
                self.assertNotIn((scene, seed, task), seen)
                seen.add((scene, seed, task))
                if seed in STRESS:
                    self.assertTrue(scene.startswith("gust"))
        self.assertEqual(len(seen), 512)

    def test_antithetic_pairs_are_clusters(self):
        self.assertEqual(pair_stats([1, -1, -1, 1]), (0, 0))
        mean, se = pair_stats([1, 0, 1, 0, 0, 0, 0, 0])
        self.assertEqual(mean, 0.25)
        self.assertAlmostEqual(se, 0.25)

    def test_duel_guard(self):
        self.assertEqual(duel([1, 0.99], 3, 1, 3, [4, 5], 0), (1, 0, "rank"))
        self.assertEqual(duel([1, 0.99], 2, 1, 3, [4, 5], 0), (0, 1, "near"))
        self.assertEqual(duel([1, 0.8], 2, 1, 3, [4, 5], 1), (0, 1, "wind"))
        self.assertIsNone(duel([1, 0.9], 2, 1, 3, [4, 5], 0))
        self.assertIsNone(duel([1, 0.999], 0, 1, 0, [4, 4], 0))

    def test_probe_eligibility(self):
        scores = {0: 1, 1: 0.97, 2: 0.82}
        self.assertEqual(local_order(scores), [0, 1])
        self.assertEqual(local_order({0: 1, 1: 0.7}), [0])
        self.assertIsNone(local_winner([0], scores, [1], [1], 4))
        self.assertIsNone(local_winner([0], scores, [2], [0], 4))
        self.assertEqual(local_winner([0, 1], scores, [3, 4], [2, 4], 4), 1)
        proof = dict(
            indices=[0, 1], calls=50, samples=[[[[1, 1], [1, 1]], [[0.3, 0.4], [0.4, 0.3]]]]
        )
        self.assertEqual(validate_probe(dict(probe=proof, calls=51), scores), 0)
        proof["samples"] *= 2
        with self.assertRaises(AssertionError):
            validate_probe(dict(probe=proof, calls=51), scores)

    def test_future_wind_is_private(self):
        env = dict(courses())["gust-1"](251104, "forward")
        g = ConfidenceFlight(env)
        original = g.impulses(env.s, None, 16, 0)
        more = g.further_shocks(0, 16, 1)
        env.wind[:] = 100
        np.testing.assert_array_equal(original, g.impulses(env.s, None, 16, 0))
        np.testing.assert_array_equal(original[0], -original[1])
        self.assertFalse(original[:, 1:].any())
        np.testing.assert_array_equal(more, g.further_shocks(0, 16, 1))
        np.testing.assert_array_equal(more[:2], -more[2:])
        self.assertFalse(np.array_equal(more, g.shocks(0, 16)))

    def test_oversize_batch_charges_nothing(self):
        t = SimpleNamespace(path=[0, 0, 0])
        p = SimpleNamespace(
            boundary=SimpleNamespace(env=object()),
            remaining_calls=lambda env: 7,
            metrics=Counter(),
        )
        self.assertIsNone(stress_samples(p, [(t, None)], np.zeros((4, 3, 3))))
        self.assertEqual(sum(p.metrics.values()), 0)

    def test_full_planner(self):
        seed = 250103
        p = make(seed, dict(courses())["slot-1"](seed, "still"), "R244", Exact)
        env = p.boundary.env
        self.assertEqual((env.call_budget, env.cpu_budget, p.c.depth), (8000, 3.0, 24))
        self.assertEqual(p.C.embed.in_features, 15)
        p.fine, p.coarse, p.span = [], [], 0.0
        env.begin()
        d = p.plan()
        self.assertTrue(d.passes and d.credits and p.coarse)
        self.assertGreater(p.metrics["appended_points"], 0)
        self.assertEqual(p.metrics["full"], 1)
        self.assertIn("regional", p.audit)
        if "wind" in p.audit:
            validate_wind(p.audit["wind"], p.audit["timing"], 16)
