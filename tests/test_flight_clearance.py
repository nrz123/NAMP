"""长通道的球体扫掠、执行滞后和存档迁移测试。"""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if find_spec("mujoco"):
    from experiments.flight_clearance import (
        CASES,
        CONTROL,
        HALF,
        RADIUS,
        RETEST,
        SOURCE,
        TRAIN,
        group_of,
        setup,
        sphere_margin,
    )
    from namp.planner import Planner
    from namp.training import training_session


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class ClearanceTest(unittest.TestCase):
    def test_swept_sphere_and_grazing(self):
        gate = (2.0, 0.0, 2.0)
        self.assertIsNone(sphere_margin((0, 0, 2), (0.5, 0, 2), gate))
        self.assertAlmostEqual(sphere_margin((1.9, 0, 2), (2, 0, 2), gate), HALF - RADIUS)
        self.assertAlmostEqual(sphere_margin((1.9, 0, 2.36), (2, 0, 2.36), gate), 0)
        # 过平面时余量为正。斜穿的球体在随后的子步仍会擦到右边缘。
        got = sphere_margin((2.0, 0.35, 2), (2.1, 0.45, 2), gate)
        self.assertLess(got, 0)
        self.assertAlmostEqual(got, HALF - 0.35 - RADIUS * np.sqrt(2))
        rng = np.random.default_rng(42)
        for _ in range(20):
            q = rng.uniform(-0.4, 0.4, size=(2, 2))
            a, b = (1.95, q[0, 0], 2 + q[0, 1]), (2.05, q[1, 0], 2 + q[1, 1])
            t = np.linspace(0, 1, 10001)
            offsets = q[0] + t[:, None] * (q[1] - q[0])
            reach = np.abs(offsets).max(axis=1) + np.sqrt(RADIUS**2 - (0.1 * t - 0.05) ** 2)
            self.assertAlmostEqual(sphere_margin(a, b, gate), HALF - max(reach), places=7)

    def test_course_and_safety_anchor(self):
        self.assertTrue(set(TRAIN).isdisjoint(CASES))
        self.assertTrue(set(RETEST) <= set(CONTROL) <= set(CASES))
        for n in ("6", "8", "10"):
            self.assertEqual(sum(group_of(i) == n for i in CASES), 18)
        for case in (142101, 142102, 142103):
            env, cfg = setup(case, group_of(case), "clear36")
            control, _ = setup(case, group_of(case), "turn36")
            self.assertEqual(env.description(), control.description())
            self.assertEqual(
                (cfg.budget, cfg.budget_cap, cfg.max_scales, cfg.depth), (28, 36, 4, 24)
            )
            self.assertTrue(cfg.paired_feedback and cfg.fit and cfg.verify_unknown)
            self.assertEqual(env.limit / 2, env.finish)
            self.assertGreater(env.finish, env.gates[-1][0])
            self.assertNotEqual(env.event([10, 0, 2, 0, 0, 0, 0]), 1)
            for x, y, z in env.gates:
                _, _, vy, vz, roll = env.curve(x)
                s = np.array([x, y, z, roll, vy, vz, 0])
                self.assertAlmostEqual(env.waypoint_reward(s), 0.30)
                self.assertEqual(env.event(s), 0)
                s[1] = y + 0.31
                self.assertLess(env.waypoint_reward(s), control.waypoint_reward(s))
                s[1] = y + HALF - RADIUS
                self.assertEqual(env.event(s), -1)
                self.assertEqual(env.waypoint_reward(s), 0)
            self.assertEqual(env.event([env.finish, 0, 2, 0, 0, 0, 0]), 1)
            self.assertEqual(env.event([1, 1.91, 2, 0, 0, 0, 0]), -1)
            self.assertEqual(env.score([env.finish, 0, 2, 0, 0, 0, 0]), 1)

    def test_delayed_command_and_fork(self):
        env, _ = setup(142101, "6", "clear36")
        a = np.array([0.5, -0.4])
        pred = env.predict(env.s, a)
        self.assertEqual(env.previous, (9.81, 0.0))
        self.assertEqual(env.contact, None)
        self.assertFalse(env.margins)
        self.assertEqual(env.model.body_mass[1], 1.0)
        self.assertEqual(env.plant.body_mass[1], env.mass)
        other = deepcopy(env)
        other.previous = (8.0, 0.4)
        np.testing.assert_array_equal(pred, other.predict(env.s, a))
        self.assertFalse(np.allclose(env.step(a), other.step(a)))
        clone = deepcopy(env)
        for j in range(3):
            np.testing.assert_array_equal(env.step(a), clone.step(a))
            self.assertEqual(env.margins, clone.margins)
            if env.contact:
                break
        clone.previous = (0, 0)
        self.assertNotEqual(env.previous, clone.previous)

    def test_delay_model_does_not_read_disturbances(self):
        env, _ = setup(142121, group_of(142121), "lag36")
        other = deepcopy(env)
        other.wind[:] = 0.0
        other.gains[:] = 0.90
        a = (0.8, -0.6)
        np.testing.assert_array_equal(env.predict(env.s, a), other.predict(other.s, a))
        self.assertFalse(np.allclose(env.step(a), other.step(a)))
        current = env.predict(env.s, a)
        env.previous = (8.0, 0.2)
        self.assertFalse(np.allclose(current, env.predict(env.s, a)))
        future = env.predict(current, a)
        env.previous = (11.0, -0.1)
        np.testing.assert_array_equal(future, env.predict(current, a))

    def test_buffer_keeps_safe_turns_and_discounts_grazing(self):
        env, _ = setup(142101, "6", "buffer36")
        old, _ = setup(142101, "6", "turn36")
        x, y, z = env.gates[0]
        safe = [x, y + 0.10, z, 0, 0, 0, 0]
        self.assertAlmostEqual(env.waypoint_reward(safe), old.waypoint_reward(safe))
        risky = [x, y + 0.34, z, 0, 0, 0, 0]
        self.assertGreater(env.waypoint_reward(risky), 0)
        self.assertLess(env.waypoint_reward(risky), old.waypoint_reward(risky))
        risky[4] = 2.0
        self.assertEqual(env.waypoint_reward(risky), 0)

    def test_restore(self):
        env, cfg = setup(142103, "10", "clear36")
        with (
            TemporaryDirectory() as tmp,
            training_session(Planner(env, cfg), Path(tmp) / "test.gz", source=SOURCE) as (
                info,
                _,
            ),
        ):
            self.assertTrue(info["loaded"])
            self.assertEqual(info["before"]["branches"], 341)
            self.assertEqual(info["before"]["visits"], 2360)
            self.assertEqual(info["before"]["c_updates"], 2995)
