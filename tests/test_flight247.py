"""Invariance certificates, independent evaluation and first-action diversity."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight246 import Measured
from benchmarks.flight247 import ARMS, SEEDS, cases, designs
from benchmarks.flight247_reference import optimize
from experiments.flight247 import make
from namp.passage import PassageUpdates, PathCache
from namp.protected import ProtectedReview, RelativeBlock, equivalent_box, protection
from scenarios.flight_guidance import LocalClearance


class Flight247Test(TestCase):
    def planner(self):
        env = dict(designs())["slot-1"](250103, "still")
        p = make(250103, env, "R247", Measured)
        env.begin()
        return p, env

    def test_paired_design(self):
        keys = set()
        for i in range(8):
            for name, cls, seed, task, order in cases(i):
                self.assertCountEqual(order, ARMS)
                self.assertEqual((seed - SEEDS.start) % 8, i)
                self.assertNotIn((name, seed, task), keys)
                keys.add((name, seed, task))
        self.assertEqual(len(keys), 576)

    def test_equivalent_box(self):
        box = SimpleNamespace(lo=(-2.0, -3.0), hi=(2.0, 3.0))

        def key(high, disks=()):
            return equivalent_box((-1.0, 0.0), high, box, (0, 1), disks)

        self.assertEqual(key((1.0, 1.0)), ((), ()))
        self.assertEqual(key((2.0, 1.0)), (((0, -2.0, 2.0),), (0,)))
        self.assertEqual(key((1.0, 1.0), ((0, 1, 1.4),)), ((), (0, 1)))
        self.assertEqual(key((1.0, 1.0), ((0, 1, 2.0),)), ((), ()))

    def test_protection(self):
        src = ["coarse", "chain", "repair", "ranked", "suffix"]
        self.assertEqual(protection([1, 0.6, 0.62, 1, 0.5], src, 0), 1)
        self.assertEqual(protection([1, 0.6, 0.64, 1, 0.5], src, 0), 2)
        self.assertEqual(protection([1, 0.6, 0.64, 1, 0.63], src, 0), 4)
        self.assertEqual(protection([0.9, 0.8], ["ranked", "coarse"], 1), 1)

    def test_path_reordering_and_translation(self):
        p, env = self.planner()
        other = PathCache(p.boundary, p.translation_axes)
        x = np.stack([env.s, env.s])
        x[1, :3] += (0.32, -0.6, 0.07)
        stats = Counter()
        a, b, c = p.probe_actions[:3]
        for actions in ((a, b), (b, c, a), (c, c)):
            observed = p.paths.fetch(x, actions, stats)
            expected = other.fetch(x, actions, Counter())
            np.testing.assert_array_equal(observed, expected)
        self.assertEqual(stats["face_calls"], 3)
        self.assertEqual(stats["path_hits"], 11)

    def test_full_planner_votes_match_fresh_classification(self):
        test = self

        class CheckedBlock(RelativeBlock):
            def edge_votes(self, p, exp, faces):
                faces = list(faces)
                actual = list(super().edge_votes(p, exp, faces))
                fresh = PassageUpdates()
                fresh.probes, fresh.extrema = self.probes, self.extrema
                test.assertEqual(actual, list(fresh.ballots(p, exp, faces)))
                yield from actual

        class CheckedReview(ProtectedReview):
            block_type = CheckedBlock

        p, env = self.planner()
        p.updates_factory = CheckedReview
        p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
        d = p.plan()
        self.assertTrue(d.passes and d.credits and p.coarse)
        self.assertGreater(p.metrics["retained_votes"], 0)
        self.assertEqual(
            p.metrics["path_requests"] - p.metrics["path_hits"], p.metrics["face_calls"]
        )
        self.assertEqual(
            (env.call_budget, env.cpu_budget, p.c.depth, p.C.embed.in_features),
            (8000, 3.0, 24, 15),
        )

    def test_cem_has_no_access_to_future_shocks(self):
        cls = dict(designs())["slalom"]

        def first(amplitude):
            env = cls(250103, "still")
            env.wind *= amplitude
            env.begin()
            result = optimize(env, LocalClearance(env), None, np.random.default_rng(42))
            self.assertTrue(0 < env.calls <= 48 * env.limit)
            return result

        for a, b in zip(first(0.0), first(-10.0), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_promoted_index_zero_is_executed_when_reviewed(self):
        from unittest.mock import patch

        from namp.deadline import GuardedPassage
        from namp.distant_routes import DistantPassage

        p = SimpleNamespace(
            robust=True,
            audit={},
            thresholds=SimpleNamespace(gap=0.1),
            boundary=SimpleNamespace(env=SimpleNamespace(limit=16, steps=0)),
            remaining_calls=lambda env: 8000,
            guidance=None,
            layer_decay=1.0,
        )
        initial = SimpleNamespace(source="ranked", clearance=0.4, path=[(0.0,)])
        other = SimpleNamespace(source="chain", clearance=0.4, path=[(1.0,)])
        review = ProtectedReview()
        review.pool = {id(initial): 0, id(other): 1}
        review.reserved = {}
        with (
            patch.object(
                DistantPassage, "alternatives", return_value=[(initial, None), (other, None)]
            ),
            patch("namp.protected.physical_score", return_value=1.0),
            patch.object(
                GuardedPassage, "select_hit", side_effect=lambda p, hits, q, report: hits[0]
            ),
            patch.object(
                review, "wind_check", side_effect=[{"choice": 0}, {"choice": 1}, None]
            ),
        ):
            for expected in [other, initial, initial]:
                best = review.select_hit(p, [initial, other], None, {})
                self.assertTrue(p.audit["guard"]["lead"])
                self.assertIs(best, expected)

    def test_sign_test_respects_cluster(self):
        from benchmarks.flight247_summary import sign_test

        rows = [dict(seed=s, gain=1) for s in (1, 1, 1, 2, 2, 2)]
        self.assertEqual(sign_test(rows), 0.5)
        for r in rows[:3]:
            r["gain"] = -1
        self.assertEqual(sign_test(rows), 1.0)

    def test_confirmation_disjoint_and_balanced(self):
        from benchmarks.flight247_confirm import ARMS as comparison
        from benchmarks.flight247_confirm import cases as confirmation

        old = {s for i in range(8) for _, _, s, _, _ in cases(i)}
        units = Counter()
        for i in range(8):
            for name, _, s, t, order in confirmation(i):
                self.assertNotIn(s, old)
                self.assertTrue(name.startswith("gust"))
                self.assertCountEqual(order, comparison)
                self.assertEqual((s - 1) % 2, i % 2)
                units[s] += 1
        self.assertEqual(len(units), 32)
        self.assertEqual(set(units.values()), {4})

    def test_cem_budget(self):
        from benchmarks.flight247_reference import cem

        cls = dict(designs())["gust+1"]
        for n in (8, 16, 24):
            row = next(cem("gust+1", cls, 250103, "still", n))
            self.assertLessEqual(row["calls"], 2 * 16 * n)
            self.assertEqual(row["arm"], "CEM" if n == 24 else f"CEM{n}")

    def test_retry_uses_the_seed_stream_even_with_named_output(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from benchmarks.flight247_summary import retry

        keys = [("gates", 271101, "forward"), ("gust+1", 270102, "still")]
        seen = []

        def record(base, folder, name, *, design, rollout):
            for scene, _, s, t, arms in design(name):
                self.assertEqual(base, 226101 + (s - 1) % 2)
                self.assertEqual(arms, ARMS[::-1])
                seen.append((scene, s, t))

        with (
            TemporaryDirectory() as folder,
            patch("benchmarks.flight240.run", side_effect=record),
            patch("benchmarks.flight224.restore", side_effect=lambda root, seed: seed),
            patch("experiments.hover181_warm.preload"),
        ):
            retry(Path(folder), keys, Path(folder), ARMS)
        self.assertCountEqual(seen, keys)
