"""窗口坐标迁移、截窗与无后继的区别。"""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

if find_spec("mujoco"):
    from collections import Counter

    from experiments.coverage import measure, motion_floor, move_window
    from namp import dynamics
    from namp.attention import SparseChain
    from namp.graph import FAIL


@unittest.skipUnless(find_spec("mujoco"), "requires navigation extra")
class CoverageTest(unittest.TestCase):
    def test_window_migration_preserves_relative_coordinates(self):
        entries = [[[4, 4], 1], [[6, 8], 0.25]]
        state = {"identity": {"window": 9}, "tree": [[[0, 0], entries, [[1, 0]], [5], [2]]]}
        move_window(state, 257)
        self.assertEqual(state["identity"]["window"], 257)
        self.assertEqual(entries, [[[128, 128], 1], [[130, 132], 0.25]])
        self.assertEqual(state["tree"][0][2:], [[[1, 0]], [5], [2]])
        with self.assertRaises(ValueError):
            move_window(state, 9)

    def test_empty_chain_vs_clipped(self):
        graph = SimpleNamespace(root=0, points=[(2,), (7,)], exp=[0])

        def run(arrivals, k):
            chain = dict(root=0, arrivals=arrivals, layers=[{0: 1}], events=Counter())
            if len(arrivals) == 1:
                chain["events"][FAIL] = 1
            else:
                chain["layers"].append({1: 1})
            credit = SimpleNamespace(features=SparseChain.from_chain(graph, chain, k))
            return measure(graph, chain, credit, k // 2)

        empty = run({0: 1}, 9)
        clipped = run({0: 1, 1: 1.0}, 9)
        visible = run({0: 1, 1: 1.0}, 11)
        self.assertEqual((empty["visible"], empty["points"], empty["fail"]), (0, 0, 1))
        self.assertEqual((clipped["visible"], clipped["points"], clipped["nearest"]), (0, 1, 5))
        self.assertEqual((visible["visible"], visible["kept"]), (1, 1))

    def test_floor_is_local_to_experiment(self):
        original = dynamics.action_widths
        states = np.zeros((6, 1))
        with motion_floor(True):
            h, _ = dynamics.adaptive_precision(states, states, states + 4)
            widths = dynamics.action_widths(h, [[0.0], [0.01]])
            self.assertAlmostEqual(widths[0], 1.0)
        self.assertIs(dynamics.action_widths, original)
