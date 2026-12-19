"""校验状态变换、锚点和公共评测条件。"""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("mujoco"):
    from experiments.flight_screen import SETTINGS, make, reference
    from scenarios.navigation import DroneGates


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class FlightScreenTest(unittest.TestCase):
    def test_features_round_trip_and_same_physics(self):
        base = DroneGates(134001)
        for name in SETTINGS:
            env, cfg = make(134001, name)
            self.assertTrue(cfg.paired_feedback and cfg.fit and cfg.verify_unknown)
            self.assertGreater(cfg.root_extra_iterations, 0)
            self.assertEqual(cfg.max_scales, 4)
            self.assertGreater(cfg.support_penalty, 0)
            np.testing.assert_array_equal(env.s, base.s)
            for x in (0, 0.5, 2.5, 4, 5.5, 8.5, 9.5):
                state = np.array([x, 0.2, 1.8, -0.3, 0.25, -0.4, 1.3])
                restored = env.feature_to_state(env.feat(state))
                np.testing.assert_allclose(restored, state, rtol=0, atol=1e-12)
                action = (0.25, -0.2)
                np.testing.assert_array_equal(
                    env.predict(state, action), base.predict(state, action)
                )

    def test_gate_and_corridor_rewards(self):
        env, _ = make(134001, "raw")
        for x, y, z in env.gates:
            np.testing.assert_allclose(reference(x), (y, z, 0, 0))
            center = (x, y, z, 0, 0, 0, 0)
            self.assertEqual(env.event(center), 0)
            self.assertAlmostEqual(env.waypoint_reward(center), 0.30)
            self.assertLess(env.waypoint_reward((x, y, z, 0, 1, 0, 0)), 0.30)
            self.assertLess(env.waypoint_reward((x, y, z, 0.4, 0, 0, 1)), 0.30)
            self.assertEqual(env.waypoint_reward((x, y + 0.55, z, 0, 0, 0, 0)), 0)
        y, z, vy, vz = reference(4.0)
        self.assertAlmostEqual(env.waypoint_reward((4.0, y, z, 0, vy, vz, 0)), 0.16)
        self.assertEqual(env.waypoint_reward((10, y, z, 0, vy, vz, 0)), 0)
