"""两步校准边界、只读观测和连续训练的回归测试。"""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

from namp.calibration import blend, grid_prefix, physical_prefix


class PrefixTest(unittest.TestCase):
    def test_absorption_and_limit(self):
        env = SimpleNamespace(
            actions=[(0,), (1,)],
            predict=lambda s, u: s + u[0] + 1,
            event=lambda s: -int(s >= 3),
            waypoint_reward=lambda s: 0.02,
        )
        actions = [(0,), (1,), (2,)]
        value, live = physical_prefix(env, 0, actions, 0.9, 2)
        np.testing.assert_allclose(value, [0.9 * (0.02 + 0.9 * 0.02), 0.9 * (0.02 - 0.9), -0.9])
        self.assertEqual(live.tolist(), [True, False, False])
        value, live = physical_prefix(env, 0, actions, 0.9, 1)
        np.testing.assert_allclose(value, [0.018, 0.018, -0.9])
        self.assertFalse(live.any())

    def test_grid_zero_tail(self):
        graph = SimpleNamespace(
            root=0,
            b=np.array([[0.2, 0.1, 0.4], [0.3, 0.4, 0.9]]),
            D=np.array([[[0, 0.5], [1.0, 0.0], [0, 0]], [[0, 0], [0, 0], [0, 0]]]),
        )
        # 根上保留拟合候选。第二步只允许两个代表动作。
        np.testing.assert_allclose(grid_prefix(graph, 3, 2), [0.4, 0.3, 0.4])

    def test_bound_and_order(self):
        q = np.array([0.02, 0.02, 0.02, -0.97])
        live = np.array([True, True, True, False])
        r = np.array([0.2, -4.0, 0.1, 10.0])
        out = blend(q, live, r, 0.002)
        self.assertAlmostEqual(max(abs(out - q)), 0.002)
        self.assertEqual(out[-1], q[-1])
        self.assertEqual(out.argsort().tolist(), [3, 1, 2, 0])
        np.testing.assert_allclose(blend(q, live, r + 3, 0.002), out)
        np.testing.assert_array_equal(blend(q, ~live, r, 0.002), q)


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class ReuseTest(unittest.TestCase):
    def test_streams(self):
        from experiments.calibrated import REPLAY, STREAMS, TASKS, TEST, donor, read, transfer

        groups = [TEST, REPLAY, *STREAMS.values()]
        self.assertEqual(len(set().union(*groups)), sum(map(len, groups)))
        for task in TASKS:
            for stream in STREAMS:
                old = read(donor(task, stream))
                new = transfer(task, stream)
                self.assertEqual(dict(new, identity=old["identity"]), old)
                self.assertEqual(new["identity"]["calibration"], "two-step-residual-v1")

    def test_read_only_and_same_graph(self):
        from benchmarks.layers import Trace
        from experiments.calibrated import OLD, TASKS
        from experiments.diverse import CFG
        from namp.planner import Planner

        a = Planner(OLD["reserve"][0](152106), CFG)
        b = Planner(TASKS["reserve"][0](152106), CFG)
        b.observe_backup = Trace(b.actions)
        x, y = a.plan(), b.plan()
        self.assertEqual(x.passes, y.passes)
        self.assertEqual(a.value_cache, b.value_cache)
        self.assertEqual([u for u, q in x.candidates], [u for u, q in y.candidates])
        self.assertEqual(len(y.passes), len(b.observe_backup.rounds))
        self.assertEqual(b.boundary.env.steps, 0)
        self.assertGreater(b.metrics["calibration_calls"], 0)
        self.assertNotIn("calibration_calls", a.metrics)
