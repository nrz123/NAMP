"""PUCT 的两个排序阶段、方向融合、延迟反馈和旧存档接续。"""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from namp import Config
from namp.attention import SparseChain, output_heads
from namp.puct import PUCT
from namp.search import Credit, candidates, settle, top_blend


def vector(*values):
    return torch.tensor(values, dtype=torch.float64)


class PUCTTest(unittest.TestCase):
    def test_shortlist_precedes_final_score(self):
        # 第二个方向未访问，探索项高。预算为 1 时它独自入围，预算增大后第一项胜出。
        node = PUCT(vector(20, 0), vector(10, 0))
        prior = vector(0.7, 0.3)
        scores, ranked = node.legacy_rank(prior, 1)
        torch.testing.assert_close(scores, vector(11 / 21, 3 / 7))
        self.assertEqual(ranked.tolist(), [1])
        self.assertEqual(node.legacy_rank(prior, 2)[1].tolist(), [0, 1])

    def test_stable_ties_at_both_stages(self):
        prior = vector(0.5, 0.5)
        self.assertEqual(PUCT.empty(2).legacy_rank(prior, 1)[1].tolist(), [0])
        node = PUCT(vector(0, 1), vector(0, 1))
        scores, ranked = node.legacy_rank(prior, 2)
        torch.testing.assert_close(scores, vector(1, 1))
        self.assertEqual(ranked.tolist(), [1, 0])

    def test_fractional_visits_are_not_rounded(self):
        node = PUCT(vector(0.2, 0.8), vector(0.18, 0.48))
        self.assertEqual(node.legacy_rank(vector(0.5, 0.5), 1)[1].tolist(), [0])
        node.update(vector(0.7, 0.3), -0.5)
        torch.testing.assert_close(node.visits, vector(0.9, 1.1))
        torch.testing.assert_close(node.returns, vector(-0.17, 0.33))

    def test_blend_new_and_existing_directions(self):
        # 两个 1.5 都向上取整。新方向按各自权重分摊，已有方向独占该次访问。
        cfg = Config(fuse_cos=0.75)
        for rows, expected, credit in (
            ([[2, 1], [1, 2]], [2, 2], [0.5, 0.5]),
            ([[1, 0], [2, 0]], [2, 0], [0, 1]),
            ([[1, 0], [0, 1]], [1, 0], [1, 0]),
        ):
            with self.subTest(rows=rows):
                step, target = top_blend(cfg, np.array(rows), vector(1, 1), torch.arange(2))
                np.testing.assert_array_equal(step, expected)
                torch.testing.assert_close(target, vector(*credit))

    def test_no_forced_fusion(self):
        # 最佳方向也低于门槛，或者第二名落后太多时，都不能凑数融合。
        for scores in (vector(0.4, 0.4), vector(1, 0.8)):
            _, target = top_blend(Config(), np.array([[1], [2]]), scores, torch.arange(2))
            torch.testing.assert_close(target, vector(1, 0))

    def test_candidate_order_and_output_slots(self):
        planner = SimpleNamespace(c=Config(), d=3, successful_directions=[])
        exp = np.array([3, 2, 0])
        rows = candidates(planner, exp)
        # 首轴到顶，第二轴只能再粗化一级，重复方向按首次出现的顺序保留。
        np.testing.assert_array_equal(
            rows, [[0, 1, 1], [0, 0, 1], [0, 1, 0], [0, 1, 2], [0, 0, 2]]
        )
        self.assertEqual(output_heads(rows, exp < 3).tolist(), [3, 2, 1, 8, 7])
        self.assertEqual(candidates(planner, np.full(3, 3)).shape, (0, 3))

    def test_window_updates_and_tensor_targets(self):
        planner = SimpleNamespace(
            c=Config(), C=Mock(), metrics=Counter(), successful_directions=[]
        )
        node = PUCT.empty(2)
        chain = SparseChain((3,), (((1,), 1.0),))
        credit = Credit(node, chain, torch.arange(2), vector(0.7, 0.3), np.array([1]))
        node.legacy_rank(vector(0.4, 0.6), 2)
        self.assertEqual(node.visits.sum().item(), 0)
        settle(planner, [credit], 0.0)
        planner.C.update.assert_not_called()
        settle(planner, [credit], -0.5)
        self.assertEqual(planner.C.update.call_count, 1)
        settle(planner, [credit], 0.5)
        self.assertEqual(planner.C.update.call_count, 3)
        torch.testing.assert_close(node.visits, vector(2.1, 0.9))
        torch.testing.assert_close(node.returns, vector(0, 0))
        torch.testing.assert_close(planner.C.update.call_args.args[1], credit.target)
