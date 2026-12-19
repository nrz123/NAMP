"""PyTorch 迁移回归。固定参考值由提交 65039a1 的旧实现使用同一存档计算。"""

import gzip
import json
import unittest

import numpy as np
import torch
from scipy.sparse import csr_matrix

from namp.attention import AttentionPriorC, SparseChain
from namp.coordinates import neighbor_weights
from scenarios.run import ROOT


class TorchPriorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (source,) = (ROOT / "history/R130/low").glob("rep2_*.json.gz")
        with gzip.open(source) as stream:
            cls.weights = json.load(stream)["weights"]

    def setUp(self):
        self.c = AttentionPriorC(3, 9, 311)
        self.c.restore_weights(self.weights)
        self.x = SparseChain(
            (9, 9, 9), (((4, 4, 4), 1.0), ((5, 4, 8), 0.25), ((2, 4, 1), 0.75))
        ).matrix
        self.heads = np.array([4, 2, 5, 1])

    def assert_prior(self, expected):
        actual = self.c.prior(self.x, heads=self.heads)
        np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)

    def test_legacy_prior_and_signed_updates(self):
        self.assert_prior(
            [0.2545649069219631, 0.2713489836241193, 0.22444560229994048, 0.24964050715397723]
        )
        self.c.update(self.x, [0, 0.375, 0, 0.625], -0.85, "real_outcome", heads=self.heads)
        self.assert_prior(
            [0.25743438812366976, 0.27003777853478433, 0.22662732302129468, 0.24590051032025126]
        )
        self.c.update(self.x, [0, 1, 0, 0], 0.75, "real_outcome", heads=self.heads)
        self.assert_prior(
            [0.2541077948815381, 0.2782110313556198, 0.2245102496416486, 0.24317092412119348]
        )

    def test_sparse_order_and_modes(self):
        self.assertIsInstance(self.c, torch.nn.Module)
        self.assertIsInstance(self.c.attention, torch.nn.MultiheadAttention)
        self.assertIsInstance(self.x, csr_matrix)
        self.assertTrue(self.c._features(self.x).is_sparse)
        self.c.eval()
        self.assert_prior(self.c.prior(self.x[[2, 0, 1]], heads=self.heads))
        self.assertEqual(len(self.c.updates), 0)
        self.c.train()
        self.assertTrue(self.c.training)
        self.assertTrue(all(p.grad is None for p in self.c.parameters()))

    def test_gradients_and_clipping(self):
        before = torch.nn.utils.parameters_to_vector(self.c.parameters()).detach()
        # 人为放大反馈以触发裁剪，检查实际参数步长与原版 0.005 × 5 相符。
        self.c.update(self.x, [1, 0, 0, 0], 50, "stress", heads=self.heads)
        after = torch.nn.utils.parameters_to_vector(self.c.parameters()).detach()
        self.assertAlmostEqual((after - before).norm().item(), 0.025, places=13)
        for name, param in self.c.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_checkpoint_round_trip_and_rejection(self):
        for name, value in self.c.checkpoint_weights().items():
            np.testing.assert_array_equal(value, self.weights[name])
        for bad in ([], [float("nan")] * 24):
            with self.assertRaises(ValueError):
                self.c.restore_weights(dict(self.weights, offset=bad))

    def test_neighbor_order_and_large_coordinates(self):
        x = 2**60
        indices, weights = neighbor_weights([(x + 1,), (x - 1,), (x + 2,)], (x,), 2)
        self.assertEqual(indices, [0, 1])
        np.testing.assert_array_equal(weights, [0.5, 0.5])
