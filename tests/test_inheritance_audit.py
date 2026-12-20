"""核对跨轮读取、显式零、缺值扣分及只读敏感性计算。"""

import unittest

from benchmarks.inheritance_audit import inspect, option
from experiments.horizon_audit import CFG, Buffer
from experiments.inheritance_audit import old_removed


class InheritanceAuditTest(unittest.TestCase):
    def row(self):
        gamma = Buffer(0).gamma
        row = dict(
            action=[0.5],
            q=0.1,
            prior=0.0,
            backup=0.01,
            missing=0.0,
            std=0.1,
            unmixed=-0.12,
            fail=[0.0, 0.03, 0.01, 0.0],
            undiscount=0.05,
            depth=1,
            hit=0.0,
            unknown=1.0,
            score=0.1 - CFG.risk_weight * 0.1,
            edges=[
                [0, 1.0, "unknown", [0, 0, 1], [8, 1], 0.0],
                [1, 1.0, "unknown", [0, 0, 2], None, None],
            ],
        )
        return row, gamma

    def test_explicit_zero_and_holdout(self):
        row, gamma = self.row()
        x = inspect(row, 8, 2, {})
        self.assertEqual((x["earlier"], x["missing"], x["cached"]), (1, 0, 1))
        self.assertEqual(x["validation_missing"], 1)
        y = option(row, x)
        self.assertAlmostEqual(y["both"], row["score"] - 0.5 * gamma)
        self.assertAlmostEqual(y["no_cache"], row["score"] - gamma)
        self.assertAlmostEqual(y["unmixed"], row["score"] - 0.22)

    def test_previous_decision_is_distinct(self):
        row, gamma = self.row()
        row["edges"][0][4:] = [[7, 4], -0.5]
        x = inspect(row, 8, 2, {})
        self.assertEqual((x["previous"], x["earlier"]), (1, 0))
        self.assertAlmostEqual(x["outside_q"], -0.25 * gamma)

    def test_no_future_or_inconsistent_lookup(self):
        row, _ = self.row()
        book = {}
        inspect(row, 8, 2, book)
        row["edges"][0][-1] = 0.4
        with self.assertRaises(AssertionError):
            inspect(row, 8, 2, book)
        row["edges"][0][-2] = [8, 3]
        with self.assertRaises(AssertionError):
            inspect(row, 8, 2, {})

    def test_fusion_rescales_remaining_weight(self):
        self.assertAlmostEqual(old_removed(0.25 * 0.8 + 0.75 * (-0.2), 0.8, 0.25), -0.2)
        self.assertEqual(old_removed(0.7, 0.5, 0), 0.7)
