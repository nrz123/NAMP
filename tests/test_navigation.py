"""仿真扩展按需安装，基础算法不依赖 MuJoCo。"""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("mujoco"):
    from benchmarks.navigation import witness
    from scenarios.navigation import DroneGates, Inertia2D


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class NavigationTest(unittest.TestCase):
    def test_queries_do_not_change_the_state(self):
        for cls in (Inertia2D, DroneGates):
            env = cls(1)
            start = env.s.copy()
            y = env.predict(env.s, (0.2, 0.6))
            env.predict(y, (1, -1))
            np.testing.assert_array_equal(env.s, start)
            self.assertEqual(env.steps, 0)
            np.testing.assert_array_equal(env.step((0.2, 0.6)), y)

    def test_swept_obstacle_and_parking(self):
        env = Inertia2D(1)
        crossing = env.predict(np.array([1, -0.32, 9, 0]), (0, 0))
        self.assertEqual(env.outcome(crossing), "obstacle")
        self.assertEqual(env.event((7.8, 0, 2, 0)), 0)
        self.assertEqual(env.event((7.8, 0, 0.3, 0)), 1)

    def test_flight_progress_and_gates(self):
        env = DroneGates(1)
        state = np.array([0, 0, 2, 0, 0, 0, 0], float)
        for i in range(1, 6):
            state = env.predict(state, (0, 0))
            self.assertEqual(state[0], i / 2)
            self.assertEqual(env.event(state), -int(i == 5))
        for x, y, z in env.gates:
            self.assertEqual(env.event((x, y, z, 0, 0, 0, 0)), 0)
            self.assertEqual(env.event((x, y, z + 0.7, 0, 0, 0, 0)), -1)
            self.assertEqual(env.event((x, y + 0.7, z, 0, 0, 0, 0)), -1)

    def test_feasible_starts(self):
        for task in ("plane", "drone"):
            for case in range(132001, 132009):
                witness(task, case)
