"""Preserve search, physical timing, held-out assignments and fallback behavior."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmarks.flight246 import Measured
from benchmarks.flight248 import cases as previous
from benchmarks.flight249 import ARMS, SCOPES, cases, designs
from experiments.flight249 import make
from namp.adaptive_discovery import AdaptiveDiscovery, arrival_score, resolution, schedule
from namp.deadline import guarded_recovery
from namp.rolling_recovery import RollingRecovery, merit, programs


class Flight249Test(TestCase):
    def test_strata_seed_streams_and_order(self):
        old = {s for i in range(8) for _, _, s, _, _ in previous(i)}
        counts = Counter()
        keys = set()
        for shard in range(8):
            for name, _, s, task, order in cases(shard):
                self.assertEqual((s - 1) % 2, shard % 2)
                self.assertNotIn(s, old)
                self.assertCountEqual(order, ARMS)
                key = (name, s, task)
                self.assertNotIn(key, keys)
                keys.add(key)
                counts[next(group for group, seeds in SCOPES if s in seeds)] += 1
        self.assertEqual(
            counts, dict(strong=256, replication=256, ordinary=96, transfer=128, persistent=128)
        )

    def test_correlated_wind_does_not_change_initial_state_or_consumed_prefix(self):
        envs = dict(designs())
        a, b = [envs[n](250103, "still") for n in ("ar-1", "gust-1")]
        np.testing.assert_array_equal(a.s, b.s)
        np.testing.assert_array_equal(a.wind[0], b.wind[0])
        np.testing.assert_allclose(
            a.wind[1:] - 0.65 * a.wind[:-1], np.sqrt(1 - 0.65**2) * b.wind[1:]
        )
        a.step((0.0,) * 4)
        kept = a.wind.copy()
        a.resample_future(101)
        np.testing.assert_array_equal(a.wind[0], kept[0])
        self.assertFalse(np.array_equal(a.wind[1:], kept[1:]))

    def test_resolution_requires_physical_slack(self):
        self.assertIsNone(resolution([]))
        self.assertEqual(resolution([(0.11, 2, 0.8)]), (1, 3, 3))
        self.assertEqual(resolution([(0.15, 0, 0.2)]), (1, 3, 3))
        self.assertEqual(resolution([(0.12, 0, 0.35)]), (1, 2, 1))
        self.assertEqual(resolution([(0.13, 1, 0.0)]), (1, 2, 1))

    def test_scoring_retains_clearance_and_downweights_late_arrival(self):
        self.assertEqual(RollingRecovery.trajectory_score, merit)
        self.assertEqual(arrival_score(12, 0.18, 0.2, 14), merit(12, 0.18, 0.2, 14))
        self.assertLess(arrival_score(14, 0.21, 0.1, 14), merit(14, 0.21, 0.1, 14))
        self.assertGreater(arrival_score(12, 0.38, 0.2, 14), arrival_score(12, 0.28, 0.2, 14))
        self.assertGreater(arrival_score(12, 0.28, 0.2, 14), arrival_score(14, 0.44, 0.2, 14))

    def test_replacements_respect_capacity_in_both_orders(self):
        review = AdaptiveDiscovery()
        initial = list(guarded_recovery(16, (-1, 1)))
        new = list(programs(16, 0.7, 0.0))
        review.replacements = [(initial[1], new[1]), (initial[3], new[3])]
        for sides in ((-1, 1), (1, -1)):
            options = list(review.recovery_policies(16, sides))
            self.assertEqual(len(options), len(initial))
            self.assertEqual(options[:2], [new[1], new[3]])
            self.assertNotIn(initial[1], options)
            self.assertNotIn(initial[3], options)
        self.assertFalse(AdaptiveDiscovery().replacements)

    def test_no_candidate_shortcut_without_evidence(self):
        p = SimpleNamespace(increment=AdaptiveDiscovery())
        with patch("namp.adaptive_discovery.allocation", return_value="pin"):
            self.assertEqual(schedule(p, None, [], {}), "pin")
            p.increment.limits = (1, 3, 3)
            self.assertEqual(schedule(p, None, [], {}), "pin")
            p.increment.limits = (1, 2, 1)
            self.assertIsNone(schedule(p, None, [], {}))

    def test_full_joint_search_and_ledger_with_certified_route(self):
        seed = 273101
        env = dict(designs())["gust+1"](seed, "still")
        p = make(seed, env, "R249", Measured)
        self.assertEqual(
            (env.call_budget, env.cpu_budget, p.c.depth, p.C.embed.in_features),
            (8000, 3.0, 24, 15),
        )
        p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
        env.begin()
        d = p.plan()
        audit = p.audit["discovery"]
        self.assertEqual(audit["limits"], (1, 2, 1))
        self.assertTrue(audit["hits"])
        self.assertEqual(len(d.passes), p.c.value_iterations)
        self.assertEqual(len(d.credits), len(d.passes))
        self.assertTrue(all(c.matrix.shape[1] == 15 for c in d.credits))
        self.assertEqual(audit["levels"], [r["nodes"][1:] for r in d.passes])
        self.assertLessEqual(audit["calls"], p.metrics["repair_calls"])
        self.assertEqual(env.calls, 57 + p.metrics["oracle_samples"])
        self.assertLessEqual(env.calls, 8000)
        self.assertEqual(env.steps, 0)
        p.execute(d)
        self.assertEqual(env.steps, 1)
