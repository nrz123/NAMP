"""Event-triggered scheduling, shared physical work and multi-post replay."""

from unittest import TestCase

import numpy as np

from benchmarks.flight234 import Gust
from benchmarks.flight235 import Gates, Slalom
from benchmarks.flight235_reference import select
from experiments import flight235
from experiments.flight203 import Limited
from namp.adaptive_routes import AdaptivePassage, Curve, Thresholds
from namp.fixed_grid import Window
from namp.route_feedback import Feedback
from scenarios.flight_guidance import RouteGuidance


class AdaptiveTests(TestCase):
    def test_thresholds_and_curve_clock(self):
        for kwargs in (
            dict(gap=-0.1),
            dict(residual=2),
            dict(skips=-1),
            dict(lookahead=0),
            dict(skips=1.5),
            dict(lookahead=True),
        ):
            with self.assertRaises(ValueError):
                Thresholds(**kwargs)
        with self.assertRaises(ValueError):
            Curve(9, 1, 2, float("nan"))
        policy = Curve(9, 1, 2, 0.5)
        env = Gates(226107, "still")
        guide = RouteGuidance(env)
        self.assertEqual(policy.action(guide, env.s), guide.control(env.s, 9, 0.5))
        self.assertEqual(policy.advance().action(guide, env.s), policy.action(guide, env.s, 1))
        self.assertEqual(policy.advance().advance(), Feedback(7))
        self.assertEqual(policy.action(guide, env.s, 2), guide.control(env.s, 7))

    def test_velocity_window_keeps_all_other_limits_and_grid(self):
        old = flight235.make(226107, "reverse")
        new = flight235.make(226107, "reverse", wider=True)
        np.testing.assert_array_equal(old.h, new.h)
        self.assertEqual(old.c, new.c)
        small, wide = Window(old), Window(new)
        self.assertEqual(small.origin, wide.origin)
        self.assertEqual(small.rules.widths, wide.rules.widths)
        for i, radius in enumerate(small.rules.radii):
            target = np.array(small.origin)
            target[i] += radius * 1.5
            self.assertFalse(small.contains(target))
            self.assertEqual(wide.contains(target), i in (6, 7))
            target[i] += radius
            self.assertFalse(wide.contains(target))
        new.boundary.env.begin()
        decision = new.plan()
        self.assertIn("screen", decision.verification)
        self.assertTrue(decision.verification["screen"]["hit"])

    def test_time_cap_reaches_every_graph_and_restores_configuration(self):
        env = Gates(226107, "reverse")
        env.limit = 2
        p = flight235.make(env.seed, env, flight235.Timed, wider=True)
        original = p.c
        for left in (2, 1):
            env.begin()
            d = p.plan()
            self.assertIs(p.c, original)
            self.assertTrue(p.chain_cache and d.credits)
            for chain in p.chain_cache.values():
                self.assertLessEqual(len(chain["layers"]), left + 1)
            p.execute(d)
        with self.assertRaises(RuntimeError):
            p.plan()
        self.assertIs(p.c, original)

    def test_forecasts_share_only_exact_state_control_pairs(self):
        p = flight235.make(226107, "still")
        env = p.boundary.env
        env.begin()
        p.window = Window(p)
        p.plan_root = p.boundary.root()
        inc = AdaptivePassage()
        a = Feedback(16, -1, 4)
        b = Feedback(16, -1, 3)
        start = env.calls
        group = inc.forecast(p, [a, b, a], "screen_calls", depth=3)
        self.assertEqual(len(group), 2)
        self.assertEqual(group[0].path, group[1].path)
        self.assertEqual(env.calls - start, 3)
        group = inc.forecast(p, [a, b], "repair_calls", depth=4)
        self.assertNotEqual(group[0].path, group[1].path)
        self.assertEqual(p.metrics["repair_calls"], 2)
        self.assertEqual(env.calls - start, 5)
        env.ceiling = env.calls
        stop = inc.forecast(p, [a], "screen_calls", depth=5)[0]
        self.assertTrue(stop.failed)
        self.assertFalse(stop.hit)
        self.assertEqual(env.calls - start, 5)

    def test_prefix_and_forced_refresh_commit_only_after_execution(self):
        env = Gates(226107, "forward")
        p = flight235.make(env.seed, env)
        grid = p.regions.grid
        for step, mode in enumerate(("proposed", "prefix", "prefix", "refreshed")):
            wind, x = env.wind.copy(), env.s.copy()
            env.begin()
            prior = p.feedback
            before = env.calls
            d = p.plan()
            info = d.verification["screen"]
            self.assertEqual(info["mode"], mode)
            if mode == "prefix":
                self.assertEqual(env.calls - before, 2)
                self.assertFalse(info["hit"])
                self.assertEqual(info["depth"], 2)
            self.assertEqual(d.passes, [])
            self.assertEqual(d.credits, [])
            self.assertFalse(p.chain_cache)
            self.assertIs(prior, p.feedback)
            self.assertIs(grid, p.regions.grid)
            self.assertEqual(p.window.origin, tuple(x))
            self.assertIn(d.action, p.root_predictions)
            np.testing.assert_equal(env.s, x)
            np.testing.assert_equal(env.wind, wind)
            p.execute(d)
            self.assertEqual(env.steps, step + 1)
            self.assertEqual(p.feedback, info["policy"].advance())
            with self.assertRaises(RuntimeError):
                p.execute(d)

    def test_large_error_forces_whole_route_check(self):
        env = Gates(226107, "forward")
        p = flight235.make(env.seed, env)
        env.begin()
        p.execute(p.plan())
        p.expected[7] += 2
        env.begin()
        d = p.plan()
        self.assertEqual(p.metrics["large_error"], 1)
        self.assertNotEqual(d.verification.get("screen", {}).get("mode"), "prefix")

    def test_recovery_uses_full_algorithm_and_restores_tracking(self):
        env = Gust(226107, "cross")
        p = flight235.make(env.seed, env)
        env.begin()
        d = p.plan()
        self.assertTrue(d.passes and d.credits)
        self.assertTrue(all(c.matrix.shape[1] == 15 for c in d.credits))
        self.assertTrue(all(c["mass_error"] < 1e-9 for c in p.chain_cache.values()))
        self.assertEqual(p.metrics["full"], 1)
        self.assertEqual(p.metrics["repair_selected"], 1)
        self.assertGreater(p.metrics["repair_calls"], 0)
        self.assertEqual(
            env.calls,
            57
            + sum(
                p.metrics[k + "_calls"]
                for k in ("face", "fine", "continuous", "review", "screen", "repair")
            ),
        )
        self.assertIsNone(p.feedback)
        p.execute(d)
        self.assertIsNotNone(p.feedback)
        self.assertIsNotNone(p.expected)
        self.assertEqual(p.skip_count, 0)

    def test_exploration_and_direction_replay_cannot_skip_planning(self):
        for explore, alternative in ((True, None), (False, 0)):
            p = flight235.make(226107, "near")
            p.explore = explore
            p.boundary.env.begin()
            d = p.plan(alternative_level=alternative)
            self.assertTrue(d.passes and d.credits)
            self.assertNotIn("screen", d.verification)
            self.assertEqual(p.metrics["screen_calls"], 0)

    def test_every_post_is_a_failure_and_free_substeps_are_reclassified(self):
        for cls in (Gates, Slalom):
            env = cls(226107, "forward")
            plain = Limited(env.seed, "forward")
            np.testing.assert_equal(plain.wind, env.wind)
            np.testing.assert_equal(plain.s, env.s)
            g = RouteGuidance(env)
            for center in env.posts:
                x = np.zeros(12)
                x[:2] = center
                self.assertEqual(env.event(x), -1)
                self.assertEqual(env.anchor_distances(x)[1], (0.0, -1.0))
                self.assertEqual(env.region_anchor_box(x - 0.001, x + 0.001), -1)
                self.assertAlmostEqual(g.clearance(x), -1)
                axis = env.goal[:2] / 3.6
                x[:2] -= 0.56 * axis
                x[6:8] = 8 * axis
                u = (0.0,) * 4
                path, _ = env.predict_paths([x], [u], (0, 1, 2))
                events = env.path_events(path)[0]
                self.assertEqual(events[-1], 0)
                np.testing.assert_allclose(
                    env.predict(x, u), path[0, np.flatnonzero(events < 0)[0]]
                )
                path[..., :2] += 3 * np.array([-axis[1], axis[0]])
                self.assertFalse(env._blocked(path).any())

    def test_rolling_reference_only_uses_metered_predictions(self):
        e = Gates(226107, "still")
        g = RouteGuidance(e)
        e.begin()
        first = select(e, g, None)
        self.assertLessEqual(e.calls, 48)
        e.resample_future(5252)
        self.assertEqual(select(e, g, None), first)
        self.assertEqual(e.steps, 0)
