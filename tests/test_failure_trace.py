"""独立检查 R164 的事件、旧值和折扣通道。"""

import unittest
from types import SimpleNamespace

import numpy as np

from benchmarks.failure_trace import variants
from experiments.failure_trace import CFG, fail, old_vector, retained, row_vector, verify_rounds
from namp.graph import DEAD, FAIL, move


class FailureTest(unittest.TestCase):
    def test_projected_anchor(self):
        lab = move((0,), (0,), FAIL)
        self.assertAlmostEqual(fail({(lab, 2): 0.4, (DEAD, 1): 0.6}), 0.4)

    def test_discount_channels(self):
        row = SimpleNamespace(
            cost=0.02,
            prob={(FAIL, 2): 1},
            validation={(DEAD, 1): 1},
            rewards={},
            validation_rewards={},
        )
        g = SimpleNamespace(rows=[[row]], dead=lambda i: False)
        v = row_vector(g, 0, 0, 2, {}, 0.8)
        np.testing.assert_allclose(v, [-0.66, 0, 0, 0.64, 0, 1, -0.66])
        fine = row_vector(g, 0, 0, 0, {}, 0.8)
        self.assertAlmostEqual(fine[1], (1 - CFG.cross_weight) * 0.64)
        self.assertAlmostEqual(fine[0], -0.02 - fine[1])
        v[6] += 0.2
        base, scale, time, history = variants([0.5], [v])
        self.assertAlmostEqual(base[0], 0.5)
        self.assertAlmostEqual(scale[0], 0.5 - 0.64 * (1 / CFG.scale_decay**2 - 1))
        self.assertAlmostEqual(time[0], 0.14)
        self.assertAlmostEqual(history[0], 0.7)

    def test_persistent_not_refreshed(self):
        row = SimpleNamespace(prob={(move((0,), (1,)), 2): 1}, validation={(FAIL, 1): 1})
        g = SimpleNamespace(
            rows=[[row]], root=0, resolve=lambda i, k: ("known", 1), points=[(0,), (1,)]
        )
        frame = dict(base=g, commit={(1,): 0.4}, backed=set())
        np.testing.assert_allclose(retained(frame, 0, 0.5), [0.5, 0.05])
        frame["backed"].add((1,))
        self.assertEqual(retained(frame, 0, 0.5), [0, 0])
        np.testing.assert_array_equal(old_vector(-1), [-1, 0, 0, 0, 0, 0, -1])

    def test_order_and_value_guards(self):
        a = dict(score=[0.0, 1e-16], std=[0.1, 0.2], q=[0.0, 1.0])
        verify_rounds([a], [dict(a, std=[0.1, 0.2 + 1e-16])])
        for bad in (dict(a, score=[1e-16, 0.0]), dict(a, q=[1e-16, 1.0])):
            with self.assertRaises(AssertionError):
                verify_rounds([a], [bad])
