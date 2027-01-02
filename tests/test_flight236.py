"""Contract checks for the R236 deadline and rate-window experiment."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight236 import Gates, WindGates
from benchmarks.flight236_reference import reserve
from experiments import flight236
from namp.continuity import Trial
from namp.deadline import (
    DeadlinePassage,
    Departure,
    GuardedPassage,
    departures,
    guarded_recovery,
    recovery,
)
from namp.fixed_grid import Window
from scenarios.flight_guidance import RouteGuidance


class DeadlineTests(TestCase):
    def test_schedule_and_execution_agree_across_both_turns(self):
        env = Gates(226107, "cross")
        g = RouteGuidance(env)
        for left in range(2, 17):
            for f in recovery(left, (-1, 1)):
                policy = f
                for i in range(left):
                    action = f.action(g, env.s, i)
                    self.assertEqual(action, policy.action(g, env.s))
                    self.assertLessEqual(max(map(abs, action)), 1)
                    policy = policy.advance()
                self.assertIsNone(policy)
                with self.assertRaises(IndexError):
                    f.action(g, env.s, left)
        for args in [
            (2, 1, 1, 2),
            (4, 1, 2, 1, 1, 3),
            (4, 0, 0, 0, 1, 2),
            (3, 1, 2, 0.5),
            (4, 1, 1, 0, 0),
        ]:
            with self.assertRaises(ValueError):
                Departure(*args)

    def test_only_roll_and_pitch_rate_windows_change(self):
        a, b = [
            flight236.make(242111, Gates(242111, "cross"), widen_rates=w) for w in (False, True)
        ]
        np.testing.assert_array_equal(a.h, b.h)
        for i, (old, new) in enumerate(
            zip(a.grid_rules.radii, b.grid_rules.radii, strict=True)
        ):
            self.assertEqual(new, 2 * old if i in (9, 10) else old)
        outcomes = []
        for p in (a, b):
            env = p.boundary.env
            env.begin()
            p.window = Window(p)
            p.plan_root = p.boundary.root()
            start = env.calls
            inc = DeadlinePassage()
            curves = [Departure(16, -1, 6, 2), Departure(16, 1, 6, 2, 1.7)]
            trials = inc.forecast(p, curves, "screen_calls")
            self.assertEqual(env.calls - start, p.metrics["screen_calls"])
            outcomes.append((p.metrics["bound_escape"], sum(t.hit for t in trials)))
            self.assertEqual(env.steps, 0)
        self.assertEqual(outcomes, [(2, 0), (0, 2)])

    def test_bounded_attitude_can_change_sign_without_moving_physical_limits(self):
        old = flight236.make(226107, "farther", widen_rates=True)
        new = flight236.make(226107, "farther", align_domain=True)
        for i, (before, after) in enumerate(
            zip(old.grid_rules.radii, new.grid_rules.radii, strict=True)
        ):
            self.assertEqual(after, before * 2 if i in (3, 4) else before)
        e = new.boundary.env
        x = np.zeros(12)
        x[0] = 4.5
        self.assertAlmostEqual(old.guidance.clearance(x), 0.10)
        self.assertAlmostEqual(new.guidance.clearance(x), 0.50)
        for axis, limit in ((0, 5), (2, 1), (3, 0.75), (4, 0.75), (5, 1)):
            at_wall = np.zeros(12)
            at_wall[axis] = limit
            self.assertEqual(e.event(at_wall), -1)
            self.assertEqual(new.guidance.clearance(at_wall), 0)
        e.begin()
        new.plan()
        self.assertEqual(new.metrics["full"], 0)
        self.assertEqual(new.metrics["proposed"], 1)

    def test_prioritize_complete_safe_approach_without_promoting_hit(self):
        g = RouteGuidance(Gates(226107, "forward"))
        p = SimpleNamespace(guidance=g, review_weight=0.1, metrics=Counter())

        def make(n, d):
            x = list(g.goal)
            x[0] += d
            return Trial(n, 6, "test", state=x, path=[1] * n, clearance=0.2)

        inc = DeadlinePassage()
        report = {}
        short, complete = make(2, 0.46), make(6, 1)
        self.assertIs(inc.select_approach(p, [short, complete], lambda j: 0, report), complete)
        self.assertIs(
            inc.select_approach(p, [short, make(1, 0.48)], lambda j: 0, report), short
        )
        self.assertEqual(p.metrics["incomplete_choice"], 1)
        self.assertNotIn("route", report)
        self.assertNotIn("witness", report)

    def test_ready_route_skips_work_and_does_not_read_disturbances(self):
        choices = []
        for seed in (123, 456):
            env = Gates(242110, "reverse")
            p = flight236.make(env.seed, env, widen_rates=True)
            env.resample_future(seed)
            env.begin()
            d = p.plan()
            self.assertFalse(d.credits or d.passes)
            self.assertTrue(d.verification["screen"]["hit"])
            self.assertEqual(p.metrics["early_choice"], 1)
            self.assertEqual(env.calls, 57 + p.metrics["screen_calls"])
            self.assertIsNone(p.feedback)
            choices.append(d.action)
            p.execute(d)
            self.assertEqual(p.feedback, d.verification["screen"]["policy"].advance())
        self.assertEqual(*choices)

    def test_full_recovery_keeps_credit_and_obeys_clock(self):
        env = Gates(226107, "reverse")
        env.limit = 3
        p = flight236.make(env.seed, env, widen_rates=True)
        env.begin()
        d = p.plan()
        self.assertTrue(d.passes and d.credits)
        self.assertTrue(all(c.matrix.shape[1] == 15 for c in d.credits))
        self.assertTrue(
            all(
                c["mass_error"] < 1e-9 and len(c["layers"]) <= 4 for c in p.chain_cache.values()
            )
        )
        self.assertEqual(p.metrics["late_replan"], 1)
        self.assertEqual(p.metrics["approach_choice"], 1)
        self.assertLessEqual(p.metrics["repairs"], 13)
        self.assertEqual(
            env.calls,
            57
            + sum(
                p.metrics[k + "_calls"]
                for k in ("face", "fine", "continuous", "review", "screen", "repair")
            ),
        )
        p.execute(d)
        self.assertFalse(p.suffix or p.feedback)

    def test_guard_does_not_increase_recovery_budget(self):
        for left in range(2, 17):
            options = list(guarded_recovery(left, (-1, 1)))
            self.assertEqual(len(options), len(list(recovery(left, (-1, 1)))))
            self.assertEqual({f.side for f in options if f.strength == 0.5}, {-1, 1})
            self.assertLessEqual(len(options), 13)
            for policy in options:
                while policy:
                    policy = policy.advance()

    def test_guard_prefers_room_and_keeps_a_last_resort(self):
        env = Gates(246113, "forward")
        p = flight236.make(env.seed, env, guarded=True)
        chooser = GuardedPassage()
        tight = Trial(0, 2, "guide", path=[0] * 2, state=env.goal, hit=True, clearance=0.05)
        wide = Trial(1, 14, "guide", path=[1] * 14, state=env.goal, hit=True, clearance=0.20)
        report = {}
        self.assertIs(chooser.select_hit(p, [tight, wide], lambda _: 0, report), wide)
        self.assertEqual(report["roomy_hits"], 1)
        self.assertIs(chooser.select_hit(p, [tight], lambda _: 0, report), tight)
        self.assertEqual(report["roomy_hits"], 0)
        env.begin()
        d = p.plan()
        self.assertTrue(d.credits and d.passes)
        choice = d.verification["continuation"]
        self.assertGreaterEqual(choice["clearance"], p.thresholds.gap)
        self.assertLessEqual(p.metrics["partial_controls"], 10)
        self.assertLessEqual(p.metrics["repairs"], 13)
        p.execute(d)
        self.assertEqual(p.feedback, choice["policy"].advance())

    def test_reference_candidates_and_wind_pairing(self):
        env = Gates(226107, "cross")
        stress = WindGates(226107, "cross")
        np.testing.assert_equal(env.s, stress.s)
        np.testing.assert_equal(env.centers, stress.centers)
        np.testing.assert_equal(3 * env.wind, stress.wind)
        g = RouteGuidance(env)
        choices = list(departures(g, env.s, 16))
        self.assertEqual(len(choices), 3)
        first = next(reserve("gates", Gates, env.seed, env.task))
        self.assertIn(
            tuple(map(float, first["action"].split())), [f.action(g, env.s) for f in choices]
        )
        self.assertLessEqual(first["calls"], 48)
