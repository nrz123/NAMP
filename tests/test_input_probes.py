"""R158 额外输入的坐标、训练隔离、错误代价与候选顺序。"""

import unittest

import numpy as np
import torch

from benchmarks.input_comparison import evaluate
from benchmarks.input_folds import full_pairs, limits
from benchmarks.input_probe import (
    SUBSETS,
    comparison,
    groups,
    order,
    preference,
    rank_metrics,
    residual,
    standardized,
)
from experiments.input_features import position
from namp.puct import PUCT


class TestProbes(unittest.TestCase):
    def test_cell_offset(self):
        # 粗点 1，宽度 4，偏移 3，覆盖细点 1 到 4，中心 2.5。
        self.assertEqual(position(np.array([2.5]), np.array([1]), (4,), (3,)), [0.0])
        self.assertEqual(position(np.array([-2.5]), np.array([-2]), (1,), (0,)), [-0.5])

    def test_zero_and_unknown(self):
        blank = dict(
            loc=[0, 0, 0],
            mass=1,
            assigned=False,
            v=0,
            hint=None,
            var=None,
            edge_var=0,
            events=[],
            reward=0,
        )
        x = groups(dict(points=[blank], delta=[0, 0, 0]))
        y = groups(dict(points=[dict(blank, assigned=True, var=0)], delta=[0, 0, 0]))
        self.assertFalse(np.array_equal(x["V"], y["V"]))
        self.assertFalse(np.array_equal(x["U"], y["U"]))
        self.assertTrue(np.array_equal(x["E"], y["E"]))
        z = groups(dict(points=[dict(blank, events=[[-1, 0.5, [2, 0, 1]]])], delta=[0, 0, 0]))
        self.assertEqual(z["E"][0], 0.5)
        self.assertTrue(np.array_equal(z["R"], x["R"]))

    def test_freeze_transform(self):
        x = standardized([[0, 1], [1, 1], [50, 3]], np.array([True, True, False]))
        np.testing.assert_array_equal(x, [[-1, 0], [1, 0], [4, 0]])
        self.assertEqual(len(set(SUBSETS)), 16)

    def test_blending(self):
        r = dict(heads=[3, 0, 9], target=[0.6, 0.4, 0], other=[0, 0, 1])
        diff = preference(r)
        self.assertEqual(diff[9], -1)
        self.assertEqual(diff[0], 0.4)
        self.assertEqual(diff[3], 0.6)
        self.assertAlmostEqual(sum(diff), 0)

    def test_reversed_pairs(self):
        x = np.array([[1.0, -1], [1.0, 1]])
        d = np.array([[1.0, -1], [1.0, -1]])
        gap = np.array([0.3, -0.5])
        args = (np.ones(2), 10)
        a = residual(x, d, d, gap, *args)
        b = residual(x, d, -d, -gap, *args)
        np.testing.assert_allclose(a, b)

    def test_rank_prior_and_scores(self):
        p = torch.tensor([0.1, 0.3, 0.3, 0.2, 0.1], dtype=torch.float64)
        node = PUCT.empty(5)
        node.visits.fill_(1)
        node.returns[4] = 0.1
        score, rank = node.rank(p, 5)
        np.testing.assert_array_equal(order(p.numpy(), score.numpy()), rank.numpy())
        self.assertEqual(rank.tolist(), [4, 1, 2, 3, 0])

    def test_immutable_tree_winner(self):
        r = dict(
            kind="new",
            logits=np.zeros(10),
            heads=[1, 0],
            q=np.array([0.5, 0.1]),
            scores=[0, 0.1],
            prior=[0.5, 0.5],
            success=[1, 0],
            task="test",
            case=1,
        )
        new, tree = list(evaluate(r, np.arange(10)))
        self.assertEqual(new[1]["selected"], 0)
        self.assertEqual(tree[1]["selected"], 1)
        self.assertAlmostEqual(next(limits([r]))["loss_floor"], 0.4)

    def test_tied_winners_and_cluster(self):
        m = rank_metrics([1, 0.5, 1 - 1e-8], np.array([2, 0, 1]))
        self.assertEqual(m["top"], 1)
        self.assertAlmostEqual(m["loss"], 1e-8)
        pair = comparison([1, -1, 0, 0], 0, [1, 1, 2, 2])
        self.assertEqual((pair["lo"], pair["hi"]), (0.0, 0.0))

    def test_no_test_seed_in_pairs(self):
        rows = [dict(heads=list(range(10)), q=np.arange(10)) for _ in range(3)]
        indices, diff, _ = full_pairs(rows, np.array([False, True, False]))
        self.assertEqual(len(indices), 45)
        self.assertEqual(set(indices), {1})
        self.assertTrue(np.all(diff.sum(axis=1) == 0))


if __name__ == "__main__":
    unittest.main()
