"""冻结评测只在副本上交换 C 权重，干预仅限第一次真实决策。"""

import unittest
from collections import Counter
from dataclasses import dataclass
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

if find_spec("mujoco"):
    from experiments.continuation import combine, extent
    from experiments.direction_probe import PATHS, force_first
    from namp import search


@unittest.skipUnless(find_spec("mujoco"), "requires navigation extra")
class ContinuationTest(unittest.TestCase):
    def test_combine(self):
        before = dict(identity="same", weights=[1], tree=[2], updates=3, branch=4)
        after = dict(identity="same", weights=[5], tree=[6], updates=7, branch=8)
        mixed = combine(after, before)
        self.assertEqual(
            mixed, dict(identity="same", weights=[5], tree=[2], updates=7, branch=4)
        )
        self.assertEqual(before["weights"], [1])
        with self.assertRaises(ValueError):
            combine(after, dict(before, identity="other"))

    def test_extent_only_counts_reached_points(self):
        planner = SimpleNamespace(h=[0.125])
        graph = SimpleNamespace(root=0, points=[(2,), (4,), (10,)], exp=[2])
        chain = dict(arrivals={0: 1, 1: 0.25}, layers=[{}, {}], events=Counter())
        self.assertEqual(extent(planner, graph, chain)["x_m"], 1.0)

    def test_intervention_uses_increments(self):
        @dataclass
        class Choice:
            direction: np.ndarray

        unchanged = Choice(np.zeros(7, dtype=int))
        env = SimpleNamespace(steps=0)
        planner = SimpleNamespace(boundary=SimpleNamespace(env=env))
        graph = SimpleNamespace(exp=np.zeros(7, dtype=int))
        with (
            patch.object(search, "choose_direction", return_value=unchanged),
            force_first(PATHS["selective"]),
        ):
            for expected in PATHS["selective"]:
                graph.exp += search.choose_direction(planner, graph, None).direction
                self.assertEqual(graph.exp.tolist(), expected)
            env.steps = 1
            self.assertIs(search.choose_direction(planner, graph, None), unchanged)
