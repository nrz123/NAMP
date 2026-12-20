"""核对应用边界、稀有锚点和评分路径。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from namp import Environment, FixedConfig, run_episode, search
from namp.diffusion import diffuse
from namp.graph import (
    FAIL,
    GOAL,
    PRUNED,
    Model,
    Row,
    discounted_coefficients,
    effective_law,
    move,
)
from namp.planner import Planner


class Line(Environment):
    """独立的一维移动任务，既有成功锚点也有失败锚点。"""

    actions = [[0], [1], [-1]]
    limit = 3
    end = 1.5

    def training_identity(self):
        return {"task": "line", "end": self.end}

    def initial(self, rng):
        return [0.0]

    def transition(self, state, action):
        return state + action

    def event(self, state):
        return int(state[0] >= self.end) - int(state[0] <= -self.end)

    def score(self, state):
        return np.clip(state[0] / self.end, -1, 1)


class RefactorTest(unittest.TestCase):
    def test_independent_application_and_resume(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "line.gz"
            first = run_episode(Line(1), path, initialize=True)
            resumed = run_episode(Line(2), path)
            self.assertEqual(first["training"]["after"], resumed["training"]["before"])
            changed = Line(2)
            changed.end += 1
            with self.assertRaisesRegex(ValueError, "incompatible"):
                run_episode(changed, path)

    def test_historical_fixed_path_uses_previous_chain(self):
        planner = Planner(Line(1), FixedConfig(max_scales=4, max_exp=6))
        built = []

        def record_chain(planner, graph):
            chain = diffuse(planner, graph)
            built.append((graph, chain))
            return chain

        with (
            patch("namp.planner.diffuse", side_effect=record_chain),
            patch.object(search, "choose_direction", wraps=search.choose_direction) as choose,
        ):
            decision = planner.plan()

        # 3 次完整迭代各建 3 级粗链。只有首轮选方向，第二、三次读取上一级的结果。
        self.assertEqual(choose.call_count, 3)
        self.assertEqual(len(decision.credits), 3)
        self.assertEqual(choose.call_args_list[0].args[1].exp.tolist(), [0])
        for call, (graph, chain) in zip(choose.call_args_list[1:], built[:2], strict=True):
            self.assertIs(call.args[1], graph)
            self.assertIs(call.args[2], chain)
        path = decision.passes[0]["path"]
        self.assertEqual([g.exp.tolist() for g, _ in built], path * 3)
        self.assertEqual(len({id(g) for g, _ in built}), 9)
        self.assertEqual([p["search"] for p in decision.passes], [True, False, False])

    def test_replay_stops_at_the_actual_scale_limit(self):
        planner = Planner(Line(1), FixedConfig(max_scales=5, max_exp=1))
        with patch.object(planner.C, "prior", wraps=planner.C.prior) as prior:
            decision = planner.plan()
        self.assertEqual(prior.call_count, 1)
        for iteration in decision.passes:
            self.assertEqual(len(iteration["depths"]), 2)
            self.assertEqual(len(iteration["depths"]), len(iteration["nodes"]))
            self.assertTrue(all(0 <= depth <= planner.c.depth for depth in iteration["depths"]))
        self.assertEqual([p["path"] for p in decision.passes], [[[1]], [[1]], [[1]]])

    def test_batched_scores_match_local_backup(self):
        def row(target):
            law = {(move((0,), (target,)), 1): 1.0}
            return Row((0,), law, discounted_coefficients(law, 0.9), 0, {}, set(), law)

        g = Model([[0], [1]], [[row(1), row(2)], [row(-1)]], (0,), [(0,), (1,)])
        g.store.update({(0,): -1, (1,): 0.5, (2,): -0.25})
        np.testing.assert_array_equal(g.scores(), [g.scores(0), g.scores(1)])
        np.testing.assert_allclose(g.scores(), [[0.45, -0.225], [-0.9, -np.inf]])
        self.assertEqual(g.plan_select().tolist(), [0, 0])

    def test_rare_anchors_survive_pruning(self):
        rare = move((0,), (2,))
        normal = move((0,), (1,))
        law = {(GOAL, 1): 0.01, (FAIL, 1): 0.01, (rare, 1): 0.01, (normal, 1): 0.97}
        self.assertEqual(
            effective_law(law, 0.025),
            {(GOAL, 1): 0.01, (FAIL, 1): 0.01, (PRUNED, 1): 0.01, (normal, 1): 0.97},
        )
