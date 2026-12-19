"""R137 的归因、排序、观测、存档与对照隔离。"""

import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from namp import Config, Environment, feedback, run_episode
from namp.attention import AttentionPriorC, SparseChain, adaptive_input
from namp.planner import Planner
from namp.puct import PUCT
from namp.search import candidates
from namp.training import _digest, training_session
from scenarios.run import ROOT
from scenarios.tanks import Dual


class Clock(Environment):
    """两个分支无论如何粗化，状态都只随步数变化。"""

    actions = [[0], [1]]
    limit = 5

    def initial(self, seed):
        return [0.0]

    def transition(self, state, action):
        return state + 1

    def event(self, state):
        return -int(state[0] == 5)

    def score(self, state):
        return state[0] / 10

    def feedback_extension(self, steps):
        return 1


class CreditTest(unittest.TestCase):
    def test_one_ranking_and_positive_first_visit(self):
        node = PUCT.empty(3)
        prior = torch.tensor([0.4, 0.39, 0.21], dtype=torch.double)
        node.update(torch.tensor([1, 0, 0]), 0.03326)
        score, order = node.rank(prior, 3)
        self.assertAlmostEqual(float(score[0]), 0.03326)
        self.assertEqual(order.tolist(), [0, 1, 2])
        # 探索能直接改变第一名，即使所有方向已经入围。
        self.assertEqual(node.rank(prior, 3, 1.4)[1][0].item(), 1)
        self.assertEqual(node.rank(prior, 1, 1.4)[1].tolist(), [1])

    def test_independent_of_clock_and_global_history(self):
        planner = Planner(Dual(435100), Config())
        exp = np.zeros(3, dtype=int)
        table = candidates(planner, exp)
        planner.successful_directions = [np.array([1, 0, 0])] * 8
        for planner.branch in (1, 272, 292):
            np.testing.assert_array_equal(candidates(planner, exp), table)

    def test_adaptive_observation(self):
        graph = SimpleNamespace(points=[(4, 4), (5, 400), (-8, 4)], exp=np.array([0, 1]))
        chain = dict(root=0, arrivals={0: 1, 1: 0.5, 2: 0.25})
        self.assertEqual(len(SparseChain.from_chain(graph, chain, 9).entries), 1)
        features, matrix, bins = adaptive_input(graph, chain, Config(), [1, -1])
        self.assertEqual(len(features.entries), 3)
        self.assertEqual(matrix.shape, (5, 3))
        np.testing.assert_array_equal(matrix.toarray()[:, -1], [0.25, 1, 0.5, -1, -2])
        self.assertLess(matrix[2, 1], 396)
        self.assertGreater(matrix[2, 1], 4)
        _, different, other = adaptive_input(graph, chain, Config(), [-1, 1])
        self.assertNotEqual(bins, other)
        self.assertFalse(np.array_equal(matrix.toarray(), different.toarray()))

    def test_negative_advantage_trains_the_alternative(self):
        model = AttentionPriorC(1, 9, 73)
        x = SparseChain((9,), (((4,), 1.0),)).matrix
        heads = torch.arange(2)
        before = model.prior(x, heads=heads)
        model.compare(x, heads, torch.tensor([1.0, -1.0], dtype=torch.double), -0.5)
        self.assertGreater(model.prior(x, heads=heads)[1], before[1])

    def test_actual_steps_and_virtual_extension_are_isolated(self):
        with TemporaryDirectory() as tmp:
            env = Clock(1)
            result = run_episode(env, Path(tmp) / "s.gz", initialize=True)
            window = result["windows"][0]
            self.assertEqual(len(window["steps"]), 4)
            self.assertEqual(window["event"], 0)
            pair = window["pair"]
            self.assertEqual(pair["until"], 5)
            self.assertEqual(len(pair["extension"]), 1)
            self.assertEqual(pair["actual"], -1)
            self.assertEqual(pair["baseline"], -1)
            self.assertEqual(pair["advantage"], 0)
            self.assertEqual(env.steps, 5)
            self.assertEqual(result["training"]["after"]["c_updates"], 0)
            self.assertEqual(result["training"]["after"]["visits"], 4)
            self.assertEqual(result["calls"], env.calls - env.steps)

    def test_only_intervened_node_receives_credit(self):
        planner = Planner(Dual(435100), Config(max_exp=6))
        planner.branch = 1
        shadow = feedback.fork(planner)
        decision = planner.plan()
        planner.execute(decision)
        env = planner.boundary.env
        first = decision.credits[0]
        self.assertGreater(len(decision.credits), 1)
        with patch.object(feedback, "rollout", return_value=(1, [], 7)):
            pair = feedback.compare(planner, shadow, decision, env.steps)
        self.assertLess(pair["advantage"], 0)
        self.assertEqual(first.node.visits.sum().item(), 2)
        self.assertAlmostEqual(first.node.returns.sum().item(), 0)
        self.assertLess(first.node.returns[first.target.argmax()].item(), 0)
        self.assertGreater(first.node.returns[first.reference[0]].item(), 0)
        self.assertEqual(decision.credits[1].node.visits.sum().item(), 0)
        self.assertEqual(shadow.boundary.env.steps, 0)
        self.assertEqual(len(planner.C.updates), 1)

    def test_checkpoint_retains_old_rows_and_resumes(self):
        (source,) = (ROOT / "history/R130/low").glob("rep2_*.json.gz")
        with gzip.open(source) as stream:
            old = json.load(stream)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.gz"
            config = Config(seed=311, verify_unknown=True)
            first = run_episode(Dual(435100), path, config, source=source)
            with gzip.open(path) as stream:
                current = json.load(stream)
            self.assertEqual(current["format"], 2)
            self.assertEqual(current["tree"][: len(old["tree"])], old["tree"])
            self.assertEqual(first["training"]["before"]["state_sha256"], _digest(old))
            p = Planner(Dual(435100), config)
            with training_session(p, path) as (info, _):
                self.assertEqual(info["before"], first["training"]["after"])
                self.assertTrue(p.legacy)
                p.plan()
                self.assertGreater(p.metrics["restored_puct_context_hits"], 0)

    def test_no_contrast_no_update(self):
        with TemporaryDirectory() as tmp:
            cfg = Config(search_budget=1)
            result = run_episode(Clock(1), Path(tmp) / "s.gz", cfg, initialize=True)
            self.assertTrue(all(w["pair"] is None for w in result["windows"]))
            self.assertEqual(result["training"]["after"]["visits"], 0)
