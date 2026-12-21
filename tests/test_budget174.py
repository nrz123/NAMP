"""独立模拟预算边界，验证整层提交、吸收、硬分配和停止。"""

import unittest
from unittest.mock import patch

from experiments.budget174 import deepen, sequential


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(tail=dict(seq=[1] * 3)), dict(tail=dict(seq=[2] * 4))]
        self.hits = []

    def query(self, j, prev, left):
        self.hits.append((j, left))
        h = len(prev["seq"]) + 1 if prev else 1
        status = "extended" if left >= 1000 else "limit"
        return dict(
            index=j,
            cmd=j,
            plan=dict(cmd=j) if status == "extended" else None,
            paid=min(1000, left),
            status=status,
            arrived=[0, 0, h],
            delta=h if status == "extended" else 0,
        )

    def test_partial_layer(self):
        z = deepen(self.rows, [0, 1], 3300, False, self.query)
        self.assertEqual(z["extra"], 3300)
        self.assertEqual(z["stop"], "limit")
        self.assertEqual([x["delta"] for x in z["items"]], [1, 1])
        self.assertEqual([len(x["plans"]) for x in z["items"]], [1, 1])
        self.assertEqual([x["paid"] for x in z["rounds"][-1]], [1000, 300])

    def test_exact_budget(self):
        z = deepen(self.rows, [0, 1], 4000, False, self.query)
        self.assertEqual([x["delta"] for x in z["items"]], [2, 2])
        self.assertEqual(z["extra"], 4000)
        self.assertEqual(len(z["rounds"]), 2)

    def test_no_completed_pair(self):
        for room in (0, 10, 1000, 1999):
            z = deepen(self.rows, [0, 1], room, False, self.query)
            self.assertEqual(z["items"], [])
            self.assertEqual(z["extra"], room)

    def test_stops_before_new_layer(self):
        z = deepen(self.rows, [0, 1], 3300, True, self.query)
        self.assertEqual(len(self.hits), 2)
        self.assertEqual(z["extra"], 2000)
        self.assertEqual(z["stop"], "forecast")
        z = deepen(self.rows, [0, 1], 2000, True, self.query)
        self.assertEqual(z["extra"], 0)
        self.assertEqual(len(self.hits), 2)

    def test_absorption_and_common_limit(self):
        def probe(j, prev, left):
            if j:
                return self.query(j, prev, left)
            self.assertIsNone(prev)
            return dict(
                index=j,
                paid=1,
                status="failed",
                arrived=[-13, 1, 1],
                cmd=-2,
                plan=None,
                delta=-0.5,
            )

        z = deepen(self.rows, [0, 1], 3750, True, probe)
        self.assertEqual(z["stop"], "target")
        self.assertEqual(z["extra"], 3001)
        self.assertEqual([len(x["seq"]) for x in z["items"]], [1, 3])
        self.assertEqual(z["items"][0]["delta"], -0.5)

    def test_odd_split(self):
        with patch("experiments.budget174.rethink", return_value=dict(cost=10)) as f:
            for split, js, budgets in [
                (True, [0, 1], [51, 50]),
                (False, [0, 1], [101, 91]),
                (True, [1], [101]),
            ]:
                f.reset_mock()
                z = sequential(None, self.rows, js, 101, {}, split)
                self.assertEqual([x.args[3] for x in f.call_args_list], budgets)
                self.assertEqual(z["extra"], len(js) * 10)
