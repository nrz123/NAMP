"""根动作补算仅改变根点前向选择，原有动作评分和访问反馈保持独立。"""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from namp import Config, Environment, fine, policy, search
from namp.abstraction import abstract_model
from namp.graph import FAIL, Model, Row, discounted_coefficients, move
from namp.planner import Planner


class Branches(Environment):
    # 前进一步到不同格点，再前进一步遇到失败锚点。显式零值优于负值。
    actions = [[0], [-1], [1], [-0.5], [0.5]]
    fixed_axes = (0, 1)
    limit = 2

    def initial(self, rng):
        return [0, 0]

    def transition(self, state, action):
        return [state[0] + 1, state[1] + action[0]]

    def event(self, state):
        return -int(state[0] >= 2)

    def score(self, state):
        return 0


def branch_planner(**kwargs):
    config = Config(value_iterations=2, max_scales=2, **kwargs)
    return Planner(Branches(1), config)


class RootCoverageTest(unittest.TestCase):
    def test_fill_missing_actions_with_fresh_search(self):
        planner = branch_planner(root_extra_iterations=8, fit=False)
        with patch.object(search, "choose_direction", wraps=search.choose_direction) as choose:
            decision = planner.plan()
        passes = decision.passes
        self.assertGreater(len(passes), 2)
        self.assertLess(len(passes), 10)
        self.assertTrue(any(passes[1]["missing"]))
        self.assertFalse(any(passes[-1]["missing"]))
        self.assertTrue(all(p["search"] and p["priors"] == 1 for p in passes))
        self.assertEqual(choose.call_count, len(decision.credits))
        self.assertEqual(choose.call_count, len(passes))
        self.assertEqual(planner.boundary.env.steps, 0)
        self.assertIsNone(planner.root_target)

    def test_cap_discounts_missing_mass_only_for_execution(self):
        planner = branch_planner(root_extra_iterations=1, fit=False)
        decision = planner.plan()
        self.assertEqual(len(decision.passes), 3)
        missing = decision.passes[-1]["missing"]
        self.assertTrue(any(missing))
        graph = fine.model(planner, [decision.root])
        np.testing.assert_array_equal(policy.root_missing(graph), missing)
        expected = graph.scores(0) - planner.layer_decay * np.array(missing)
        np.testing.assert_allclose([v for _, v in decision.candidates], expected)
        self.assertEqual(decision.verification["unknown"], 0)

    def test_fixed_fitted_action_is_preserved(self):
        planner = branch_planner(root_extra_iterations=8)
        planner.plan_root = planner.boundary.root()
        planner.root_target = (0.25,)
        with patch.object(fine, "_fit_control", return_value=(-0.25,)):
            active, graph, chain = fine.build(planner, planner.plan_root)
            rebuilt = fine.model(planner, active)
        self.assertEqual(graph.rows[0][chain["selected"][0]].action, (0.25,))
        self.assertEqual(rebuilt.rows[0][rebuilt.plan_select()[0]].action, (0.25,))

    def test_zero_and_failure_are_covered(self):
        def row(j, target):
            law = {(target, 1): 1.0}
            return Row((j,), law, discounted_coefficients(law, 0.9), 0, {}, set(), law)

        rows = [row(0, FAIL), row(1, move((0,), (1,))), row(2, move((0,), (2,)))]
        g = Model([[0]], [rows], (0,), [(0,)])
        g.store[(1,)] = 0.0
        self.assertEqual(policy.root_missing(g), [0, 0, 1])
        self.assertEqual(policy.next_root_action(g, [0, 0, 1], 3, Counter()), (2,))
        g.root_choice = 2
        self.assertEqual(g.plan_select()[0], 2)
        self.assertEqual(g.best_action(0, g.values())[0], 1)

    def test_tight_root_budget_prefers_missing_successors(self):
        # 只剩一个名额。高概率点有显式零值，低概率点未赋值。
        planner = SimpleNamespace(
            c=Config(budget=2, budget_cap=2), point_budget=2, metrics=Counter()
        )
        graph = SimpleNamespace(n=1, root_choice=0, store={(1,): 0.0})
        edges = [
            (0, ("unknown", (1,)), 1.0, 0.8, {1: 0.8}),
            (0, ("unknown", (2,)), 1.0, 0.2, {2: 0.2}),
        ]
        self.assertEqual(fine._admit(planner, [0], graph, edges), {(2,): 1})
        graph.root_choice = None
        self.assertEqual(fine._admit(planner, [0], graph, edges), {(1,): 1})

    def test_independent_interpolation_when_fine_budget_is_full(self):
        # 两个点投影后仍为两个不同粗点。第二个点继续向图外移动。
        law = {(move((0,), (2,)), 1): 1.0}
        row = Row((0,), law, {}, 0, {}, set(), law)
        graph = Model([[0], [1]], [[row], [row]], (0,), [(0,), (2,)])
        for independent, expected in [(False, 2), (True, 3)]:
            p = SimpleNamespace(
                c=Config(interp_budget=1, independent_interp=independent),
                point_budget=2,
                d=1,
                gamma=0.97,
                layer_decay=0.97,
                metrics=Counter(),
                chain_cache={},
                attach_values=lambda g: g,
            )
            self.assertEqual(abstract_model(p, graph.law_view(), [1]).n, expected)
