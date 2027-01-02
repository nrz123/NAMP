"""Certified rolling recoveries, causal proposal generation and the R248 design."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from benchmarks.flight246 import Measured
from benchmarks.flight247 import cases as previous
from benchmarks.flight247_confirm import cases as confirmation
from benchmarks.flight248 import ARMS, SCOPES, cases, designs
from experiments.flight248 import make
from namp.protected import ProtectedReview
from namp.rolling_recovery import Program, RollingRecovery, merit, programs, rank, winner
from scenarios.flight248 import PassageFlight


class Flight248Test(TestCase):
    def test_disjoint_starts_and_both_streams(self):
        old = {s for f in (previous, confirmation) for i in range(8) for _, _, s, _, _ in f(i)}
        counts = Counter()
        keys = set()
        for shard in range(8):
            for name, _, s, t, order in cases(shard):
                self.assertEqual((s - 1) % 2, shard % 2)
                self.assertNotIn(s, old)
                self.assertCountEqual(order, ARMS)
                self.assertNotIn((name, s, t), keys)
                keys.add((name, s, t))
                counts[next(group for group, seeds in SCOPES if s in seeds)] += 1
        self.assertEqual(counts, dict(strong=256, replication=128, ordinary=192, transfer=64))

    def test_no_read_of_future_disturbance_and_mirrored_gaps(self):
        signs = []
        for scene in ("gust-1", "gust+1"):
            env = dict(designs())[scene](250103, "still")
            env.s[3:] = 0
            g = PassageFlight(env)
            before = g.section(env.s, 16)
            env.wind[:] = 100.0
            self.assertEqual(before, g.section(env.s, 16))
            self.assertIsNone(g.section(env.s, 1))
            self.assertAlmostEqual(before[0], 2.4)
            signs.append(before[-1])
        self.assertGreater(signs[1], 0.0)
        self.assertAlmostEqual(signs[0], -signs[1])

    def test_bias_perturbs_only_two_variable_templates(self):
        a, b = [list(programs(12, 0.6, v)) for v in (-0.6, 0.6)]
        self.assertEqual(a[:7], b[:7])
        self.assertNotEqual(a[-2], b[-2])
        self.assertNotEqual(a[-1], b[-1])
        for length in range(2, 17):
            for f in programs(length, 1.85, 1.0):
                self.assertEqual(f.remaining, length)
                self.assertLessEqual(max(map(abs, f.lateral)), 2.0)
        for invalid in [(), (float("nan"),), (2.1,)]:
            with self.assertRaises(ValueError):
                Program(invalid, 0)

    def test_advance_preserves_schedule(self):
        env = dict(designs())["gust-1"](250103, "still")
        g = PassageFlight(env)
        for f in programs(10, 0.25, 0.6):
            current = f
            for i in range(10):
                self.assertEqual(f.action(g, env.s, i), current.action(g, env.s))
                current = current.advance()
            self.assertIsNone(current)
            with self.assertRaises(IndexError):
                f.action(g, env.s, 10)

    def test_robust_choice_and_rejection(self):
        rows = [[0.25, 4, 0.10, 0.6, [0]], [0.24, 4, 0.1, 0.6, [0]], [0.22, 4, 0.10, 0.6, [1]]]
        ids = rank(rows)
        self.assertEqual(ids, [0, 2])
        self.assertEqual(winner(rows, ids, None), 0)
        bad = [[-1, 0], [0.02, 0.08]]
        self.assertEqual(winner(rows, ids, [bad, [[1, 1], [0.12, 0.15]]]), 2)
        self.assertEqual(winner(rows, ids, [bad, bad]), -1)
        self.assertEqual(winner([], [], None), -1)
        self.assertGreater(merit(4, 0.3, 0.2, 5), merit(5, 0.3, 0.2, 5))

    def test_fallback_does_not_revive_a_failed_prefix(self):
        u = RollingRecovery()
        env = SimpleNamespace(steps=5, limit=16, s=None)
        p = SimpleNamespace(
            boundary=SimpleNamespace(env=env),
            regions=SimpleNamespace(hints={}),
            preference=(1, 0.1),
            thresholds=SimpleNamespace(skips=2),
            skip_count=0,
            guidance=SimpleNamespace(scale=0.17, section=lambda *a: [1.0, 0.6, 0.0, 0.3]),
            feedback=None,
            remaining_calls=lambda env: 8000,
            metrics=Counter(full=1),
            audit={},
        )
        with (
            patch.object(u, "forecast", return_value=[SimpleNamespace(hit=False)]),
            patch.object(ProtectedReview, "after_observation", return_value=None) as fallback,
        ):
            self.assertIsNone(u.after_observation(p))
            fallback.assert_called_once_with(p)
        self.assertEqual(p.audit["roll"]["chosen"], -1)
        self.assertEqual(p.skip_count, 2)

    def test_joint_discovery_and_metered_next_decision(self):
        seed = 250103
        env = dict(designs())["slot-1"](seed, "still")
        p = make(seed, env, "R248", Measured)
        self.assertEqual(
            (env.call_budget, env.cpu_budget, p.c.depth, p.C.embed.in_features),
            (8000, 3.0, 24, 15),
        )
        p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
        env.begin()
        d = p.plan()
        self.assertTrue(d.passes and d.credits and p.coarse)
        self.assertNotIn("roll", p.audit)
        p.execute(d)
        env.begin()
        start = env.calls
        d = p.plan()
        z = p.audit["roll"]
        self.assertLessEqual(z["calls"], env.calls - start)
        self.assertLessEqual(z["calls"], 14 * 15)
        self.assertLessEqual(z["stress"], z["calls"])
        if z["chosen"] >= 0:
            self.assertFalse(d.passes)
            self.assertEqual(tuple(z["rows"][z["chosen"]][4]), d.action)
            self.assertTrue(d.verification["screen"]["hit"])
