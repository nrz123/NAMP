"""Mirrored exposure, truncated forecasts and one-step impossibility checks."""

from unittest import TestCase

import numpy as np

from benchmarks.flight235_reference import select
from benchmarks.flight237 import designs
from benchmarks.flight237_reference import control
from benchmarks.flight237_replay import check_pair, envelope, forced_step
from namp.deadline import departures
from scenarios.flight237 import OPENINGS, wall
from scenarios.flight_guidance import RouteGuidance


class WallTests(TestCase):
    def test_openings_have_fixed_sign_for_both_streams(self):
        walls = dict(designs())
        for seed in range(242101, 242109):
            for name, (d, lo, hi) in OPENINGS.items():
                a, b = walls[name + "-1"], walls[name + "+1"]
                check_pair(a, b, seed, "forward")
                for sign, cls in ((-1, a), (1, b)):
                    env = cls(seed, "forward")
                    axis = env.goal[:2] / env.distance
                    normal = sign * np.array([-axis[1], axis[0]])

                    def point(offset):
                        return d * axis + offset * normal

                    self.assertLess(env.clearance(point(0)), 0)
                    self.assertAlmostEqual(env.clearance(point(lo)), 0)
                    self.assertGreater(env.clearance(point(lo + 0.1)), 0)
                    if hi is not None:
                        self.assertAlmostEqual(env.clearance(point(hi)), 0)
                        self.assertLess(env.clearance(point(hi + 0.1)), 0)
        with self.assertRaises(ValueError):
            wall("bank", 0)

    def test_short_review_keeps_long_control_deadline(self):
        env = dict(designs())["bank-1"](242103, "forward")
        env.begin()
        guidance = RouteGuidance(env)
        options = list(departures(guidance, env.s, 16))
        policy = select(env, guidance, None, departures, horizon=2)
        self.assertIn(policy, options)
        self.assertGreater(policy.remaining, 2)
        self.assertEqual(env.calls, 6)
        self.assertEqual(env.steps, 0)
        for h in (True, 0, -1):
            with self.assertRaises(ValueError):
                select(env, guidance, None, departures, horizon=h)

    def test_delayed_controller_cannot_read_geometry_before_reveal(self):
        rows = [
            list(control(scene, cls, 242101, "forward", "delay4")) for scene, cls in designs()
        ]
        for seq in rows:
            self.assertGreaterEqual(len(seq), 4)
            self.assertEqual([x["action"] for x in seq[:4]], [x["action"] for x in rows[0][:4]])
        self.assertTrue(any(seq[-1]["post_hit"] for seq in rows))

    def test_outer_disk_contains_simulated_positions_and_certifies_contact(self):
        env = dict(designs())["slot+1"](242104, "forward")
        env.begin()
        self.assertEqual(forced_step(env), 0)
        with self.assertRaises(ValueError):
            envelope(env, env.substeps + 1)
        axis = env.goal[:2] / env.distance
        env.s[:2] = env.centers[0] - (env.post_radius + 0.04) * axis
        env.s[6:8] = 2.4 * axis
        self.assertEqual(forced_step(env), 1)
        actions = np.vstack([env.actions, np.random.default_rng(42).uniform(-1, 1, (64, 4))])
        states = np.repeat(env.s[None, :], len(actions), axis=0)
        path = np.empty((len(actions), env.substeps, 12))
        env.predict_many(states, actions, state_path=path)
        for i in range(env.substeps):
            center, radius = envelope(env, i + 1)
            self.assertLessEqual(
                np.linalg.norm(path[:, i, :2] - center, axis=1).max(), radius + 1e-12
            )
        self.assertTrue((env.path_events(path)[:, 0] == -1).all())
