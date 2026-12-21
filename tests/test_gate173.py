"""条件回退、加权与中断边界的独立小例。"""

import unittest

import numpy as np

from benchmarks.gate173_cost import bill, threshold
from experiments.gate173 import confidence, rank


class GateTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(A=v, cmd=i - 1, tail=dict(seq=[i - 1]), action=[(i - 1) / 2])
            for i, v in enumerate((0.5, 0.4, 0.3))
        ]
        self.one = dict(
            index=0,
            status="extended",
            plans=[dict(score=v) for v in (0.2, -0.4, -0.8)],
            delta=-0.5,
            cost=120,
        )
        self.two = dict(index=1, status="failed", plans=[dict(score=0.4)], delta=-0.6, cost=80)
        self.cut = dict(index=1, status="limit", plans=[], delta=0, cost=50)

    def test_partial(self):
        items = [self.one, self.cut]
        for a in "AD":
            np.testing.assert_allclose(rank(self.rows, items, a), [0.5, 0.4, 0.3])
        for a in "BC":
            np.testing.assert_allclose(rank(self.rows, items, a), [0, 0.4, 0.3])
        self.assertAlmostEqual(confidence(self.one, 1), 1 / 3)
        self.assertAlmostEqual(rank(self.rows, items, "E")[0], 0.5 - 0.5 / 3)
        self.assertEqual(confidence(self.cut, 1), 0.0)

    def test_two(self):
        items = [self.one, self.two]
        for a in "CD":
            v = rank(self.rows, items, a)
            self.assertTrue(np.isneginf(v[2]))
            self.assertEqual(v.argmax(), 0)
        self.assertEqual(rank(self.rows, items, "B").argmax(), 2)
        self.assertAlmostEqual(confidence(self.two, 2), 0.5)
        np.testing.assert_allclose(rank(self.rows, items, "E"), [0.5 - 0.5 * 2 / 3, 0.1, 0.3])
        self.assertEqual(self.rows[0]["A"], 0.5)

    def test_empty_and_zero(self):
        for a in "ABCDE":
            np.testing.assert_allclose(rank(self.rows, [], a), [0.5, 0.4, 0.3])
        z = dict(self.one, plans=[dict(score=x) for x in (0, -1, 0)])
        self.assertAlmostEqual(confidence(z, 2), 2 / 3)
        self.assertEqual(confidence(dict(self.two, plans=[]), 2), 1.0)

    def test_capped_replay(self):
        z = dict(base=100, items=[self.one, self.two], rows=self.rows, choices=dict(A=0, D=1))
        z["items"][0] = dict(self.one, delta=-0.9)
        self.assertEqual(threshold(z), 300)
        self.assertEqual(bill(z, 300, True), ([0.0], 300, 2))
        self.assertEqual(bill(z, 299, True), ([-0.5], 299, 1))
        z["items"] = [self.one]
        z["choices"]["D"] = 0
        self.assertEqual(threshold(z), 100)
        self.assertEqual(bill(z, 4000, True), ([-0.5], 100, 0))
        self.assertEqual(bill(z, 4000, False), ([-0.5], 220, 1))
