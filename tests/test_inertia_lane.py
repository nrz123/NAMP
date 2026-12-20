"""锚点只能改变内部奖励，不能改变真实动力学、初态、终止条件和源存档。"""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

if find_spec("mujoco"):
    from benchmarks.inertia_lane import TESTS, compare
    from benchmarks.inertia_order import concordance
    from benchmarks.inertia_signal import union_values
    from experiments.inertia import CASES as DEVELOPMENT
    from experiments.inertia import GROUPS, H, group
    from experiments.inertia_lane import ARMS, CASES, CONFIGS, SOURCE, greedy, read, setup
    from namp.graph import DEAD, GOAL, move
    from namp.training import _summary


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class LaneTest(unittest.TestCase):
    def test_strata_and_checkpoint(self):
        self.assertTrue(set(CASES).isdisjoint(DEVELOPMENT))
        for g in GROUPS:
            self.assertEqual(sum(group(c) == g for c in CASES), 24)
        state = _summary(read(SOURCE))
        self.assertEqual((state["c_updates"], state["visits"]), (693, 414))
        self.assertEqual(CONFIGS["base"], CONFIGS["lane"])
        self.assertEqual(CONFIGS["small"], CONFIGS["tight"])

    def test_reward_is_separate(self):
        for case in CASES:
            base, lane = setup(case, "base"), setup(case, "lane")
            np.testing.assert_array_equal(lane.s, base.s)
            self.assertEqual(lane.training_identity(), base.training_identity())
            for a in base.actions:
                state = base.predict(base.s, a)
                np.testing.assert_array_equal(lane.predict(lane.s, a), state)
                self.assertEqual(base.event(state), lane.event(state))
                self.assertEqual(base.waypoint_reward(state), 0.0)
                self.assertTrue(0 <= lane.waypoint_reward(state) <= 0.30)
            self.assertEqual(lane.steps, 0)
            self.assertEqual(lane.calls, len(lane.actions))

    def test_greedy_cost(self):
        env = setup(CASES[0], "greedy")
        row = greedy(env)
        self.assertTrue(env.steps == H or env.event(env.s))
        self.assertEqual(env.calls - env.steps, 9 * len(row["steps"]))

    def test_fine_only_union(self):
        origin = (0, 0)
        dest = (1, 0)
        a = (origin, (1, 0), False)
        b = (dest, (0, 1), True)
        graph = {
            a: SimpleNamespace(prob={(move(origin, dest), 1): 0.6, (DEAD, 1): 0.4}),
            b: SimpleNamespace(prob={(GOAL, 1): 1.0}),
        }
        scores, chances = union_values(SimpleNamespace(row_cache=graph, gamma=0.9))
        self.assertAlmostEqual(scores[a], 0.6 * 0.9**2)
        self.assertAlmostEqual(chances[a], 0.6)
        del graph[b]
        scores, chances = union_values(SimpleNamespace(row_cache=graph, gamma=0.9))
        self.assertEqual(scores[a], 0.0)
        self.assertEqual(chances[a], 0.0)

    def test_order(self):
        q = np.array([1.0, 0.0, 0.0])
        self.assertEqual(concordance(q, q), 1.0)
        self.assertEqual(concordance(q, -q), 0.0)
        self.assertEqual(concordance(q, q * 0), 0.5)
        self.assertIsNone(concordance(q * 0, q))

    def test_comparisons(self):
        rows = [
            dict(case=c, arm=a, goal=int(a == "lane" and c < CASES.start + 8))
            for c in CASES
            for a in ARMS
        ]
        results = compare(rows)
        self.assertEqual(len(results), len(TESTS))
        self.assertEqual(results[0]["only_arm"], 8)
        self.assertEqual(results[0]["holm"], 4 * 2 / 256)
        self.assertEqual(results[-1]["p"], 1.0)
