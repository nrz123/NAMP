"""Continuous proof, receding-horizon control and witnessed coarse-work limits."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from experiments import flight226, flight233
from namp.continuity import RoutePassage, Trial, _evaluate, remember
from namp.graph import GOAL, move
from namp.interface import action_row
from namp.witness import measured_returns


class RouteTests(TestCase):
    def test_only_state_continuous_path_reconstructs(self):
        a, b = (0.0,), (1.0,)
        edge = (move((0,), (1,)), 1)
        start = action_row(a, {edge: 1}, 0.97)
        start.front = {edge: {1: 1}}
        end = action_row(b, {(GOAL, 1): 1}, 0.97)
        routes = {}

        def solve(mid, horizon):
            return measured_returns(
                0,
                {(0, a): start, (mid, b): end},
                {(0, a): 1, (mid, b): 3},
                lambda h: int(h == 3),
                0.97,
                horizon,
                routes=routes,
            )

        self.assertEqual(solve(1, 2), {a: 0.97**2})
        self.assertEqual(routes, {a: (a, b)})
        self.assertEqual(solve(2, 2), {})
        self.assertEqual(routes, {})
        self.assertEqual(solve(1, 1), {})
        start.front = {}
        self.assertEqual(solve(1, 2), {})

    def test_no_carry_on_terminal_or_changed_action(self):
        p = SimpleNamespace(metrics=Counter())
        d = SimpleNamespace(action=(1,), verification={"continuation": {"route": ((1,), (0,))}})
        remember(p, d, 0)
        self.assertEqual(p.suffix, ((0,),))
        remember(p, d, -1)
        self.assertEqual(p.suffix, ())
        d.action = (0,)
        remember(p, d, 0)
        self.assertEqual(p.suffix, ())

    def test_recheck_requires_goal_in_window_and_remaining_time(self):
        update = RoutePassage()
        env = SimpleNamespace(limit=2, steps=0, feat=lambda x: x)
        sim = SimpleNamespace(env=env, state=lambda h: h, event=lambda h: int(h == 2))
        p = SimpleNamespace(
            boundary=sim,
            suffix=((1,), (2,)),
            c=SimpleNamespace(depth=8),
            root_predictions={(1,): 1},
            metrics=Counter(),
            window=SimpleNamespace(contains=lambda x: True),
            tail_cap=6,
            remaining_calls=lambda env: 3,
        )
        update.targets[1, (2,)] = 2
        self.assertTrue(update.check_prefix(p))
        env.steps = 1
        self.assertFalse(update.check_prefix(p))
        env.steps = 0
        p.window.contains = lambda x: x != 2
        self.assertFalse(update.check_prefix(p))
        p.window.contains = lambda x: True
        update.targets[1, (2,)] = 4
        self.assertFalse(update.check_prefix(p))
        p.remaining_calls = lambda env: 0
        self.assertFalse(update.check_prefix(p))
        self.assertEqual(p.metrics["suffix_valid"], 1)

    def test_fresh_trials_share_prefix_stop_on_failure_and_respect_cap(self):
        env = SimpleNamespace(event=lambda x: int(x == 2) - int(x == -1), feat=lambda x: x)
        sim = SimpleNamespace(env=env, state=lambda h: h)
        p = SimpleNamespace(
            boundary=sim,
            metrics=Counter(),
            window=SimpleNamespace(contains=lambda x: True),
            tail_cap=2,
            remaining_calls=lambda env: 2,
            increment=RoutePassage(),
            guidance=None,
        )
        env.predict_many = lambda states, actions: [
            x + a[0] for x, a in zip(states, actions, strict=True)
        ]

        def trial(a):
            return Trial(0, 3, "suffix", ((1,), (a,), (1,)), [(1,)], 1, 1)

        a, b, c = trial(1), trial(1), trial(-2)
        report = {"calls": 0}
        _evaluate(p, [a, b, c], report)
        self.assertTrue(a.hit and b.hit and c.failed)
        self.assertEqual(p.metrics["oracle_samples"], 2)
        self.assertEqual(report["calls"], 2)
        d = trial(1)
        _evaluate(p, [d], report)
        self.assertFalse(d.hit)
        self.assertEqual(p.metrics["tail_cuts"], 1)

    def test_guidance_bounds_and_response_to_velocity(self):
        p = flight233.make(226107, "still")
        env = p.boundary.env
        x = env.s.copy()
        for horizon in range(1, 17):
            for h in p.guidance.horizons(x, horizon):
                self.assertTrue(0 < h <= horizon)
                self.assertLessEqual(max(map(abs, p.guidance.control(x, h))), 1)
        y = x.copy()
        y[6:9] = env.goal / 1.5
        self.assertNotEqual(p.guidance.control(x, 10), p.guidance.control(y, 10))

    def test_real_execution_commits_only_verified_controls(self):
        p = flight233.make(226107, "near", budget=flight226.Budget(depth=8))
        env = p.boundary.env
        wind = env.wind.copy()
        env.begin()
        x = env.s.copy()
        d = p.plan()
        first = d.verification["continuation"]
        self.assertIn("route", first)
        self.assertEqual(first["route"][0], d.action)
        self.assertEqual(p.suffix, ())
        self.assertGreater(len(d.credits), 0)
        self.assertTrue(all(c.matrix.shape[1] == 15 for c in d.credits))
        self.assertTrue(all(c["mass_error"] < 1e-9 for c in p.chain_cache.values()))
        self.assertLessEqual(p.metrics["review_calls"], p.tail_cap)
        self.assertEqual(
            env.calls,
            57 + sum(p.metrics[k + "_calls"] for k in ("face", "fine", "continuous", "review")),
        )
        np.testing.assert_array_equal(env.s, x)
        np.testing.assert_array_equal(env.wind, wind)
        p.execute(d)
        self.assertEqual(p.suffix, first["route"][1:])
        with self.assertRaises(RuntimeError):
            p.execute(d)
        env.begin()
        p.plan()
        self.assertEqual(p.metrics["suffix_offered"], 1)
        self.assertEqual(p.metrics["suffix_valid"], 1)
        self.assertGreater(p.metrics["local_graphs"], 0)
        for graph, _ in p.chain_cache:
            if graph.source_exp is not None:
                self.assertLessEqual(len(graph.points), 4)
        self.assertEqual(p.window.origin, tuple(env.s))
        np.testing.assert_array_equal(env.wind, wind)
