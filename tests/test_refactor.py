"""核对应用边界、稀有锚点和评分路径。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from namp import Config, Environment, run_episode, search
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

    def test_one_build_per_selected_scale(self):
        planner = Planner(Line(1), Config())
        with patch.object(search, "abstract_model", wraps=search.abstract_model) as build:
            decision = planner.plan()
        self.assertEqual(build.call_count, len(decision.credits))
        self.assertGreater(build.call_count, 0)
        self.assertEqual([p["search"] for p in decision.passes], [True, False, False])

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
