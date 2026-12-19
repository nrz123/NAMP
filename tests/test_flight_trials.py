"""随机赛道的可复现性、坐标变换、执行端扰动和完整配置。"""

import unittest
from copy import deepcopy
from importlib.util import find_spec

import numpy as np

if find_spec("mujoco"):
    from experiments.flight_trials import CASES, GROUPS, NAMES, FlightTrial, setup
    from scenarios.navigation import DroneGates


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class FlightTrialsTest(unittest.TestCase):
    def test_matched_scenarios_and_references(self):
        for case in CASES:
            start = FlightTrial(case, "wide").s
            for group in GROUPS:
                left, right = [setup(case, group, name) for name in NAMES]
                self.assertEqual(left[0].description(), right[0].description())
                for env, cfg in (left, right):
                    np.testing.assert_array_equal(start, env.s)
                    np.testing.assert_allclose(env.curve(0)[:2], start[1:3])
                    self.assertTrue(cfg.paired_feedback and cfg.fit and cfg.verify_unknown)
                    self.assertGreater(cfg.root_extra_iterations, 0)
                    self.assertEqual((cfg.depth, cfg.max_scales), (24, 4))
                    self.assertEqual(
                        env.training_identity(), DroneGates(case).training_identity()
                    )
                    self.assertEqual(len(env.gates), 4 if group in ("tight", "gust") else 3)
                    for x, y, z in env.gates:
                        self.assertEqual(2 * x, round(2 * x))
                        np.testing.assert_allclose(env.curve(x), [y, z, 0, 0], atol=1e-12)
                        centered = np.array([x, y, z, 0, 0, 0, 0])
                        self.assertAlmostEqual(env.waypoint_reward(centered), 0.30)
                        self.assertEqual(env.event(centered), 0)
                        centered[1] = y + env.half_width
                        self.assertEqual(env.event(centered), -1)
                    for x in np.arange(0, 10.1, 0.5):
                        s = start.copy()
                        s[0] = x
                        np.testing.assert_allclose(
                            env.feature_to_state(env.feat(s)), s, atol=1e-12
                        )

    def test_wind_only_on_execution_and_same_in_forks(self):
        for case in CASES:
            nominal, _ = setup(case, "tight", "error")
            gust, _ = setup(case, "gust", "error")
            self.assertEqual(nominal.gates, gust.gates)
            copy = deepcopy(gust)
            self.assertIs(copy.waypoint_reward.__self__, copy)
            for a in ((0.15, 0.2), (-0.2, 0.1), (0.25, -0.5)):
                s = gust.s.copy()
                before = gust.steps
                estimate = gust.predict(s, a)
                np.testing.assert_array_equal(estimate, nominal.predict(s, a))
                np.testing.assert_array_equal(gust.s, s)
                self.assertEqual(gust.steps, before)
                actual = gust.step(a)
                self.assertFalse(np.allclose(estimate, actual))
                np.testing.assert_array_equal(actual, copy.step(a))
                self.assertEqual(actual[0], (before + 1) / 2)
