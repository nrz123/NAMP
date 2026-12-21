"""固定首档、后缀替换与统一预算。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from experiments.repair176 import Meter, alternatives, applied, pivot, rollout, schedule


class RepairTest(unittest.TestCase):
    def setUp(self):
        env = Meter(176100)
        env.s[:] = 0
        self.p = SimpleNamespace(boundary=SimpleNamespace(env=env))
        self.rows = [
            dict(cmd=i, tail=dict(seq=[i] * 3, mass=0.25), priority=2 - i, A=0.8)
            for i in (0, 1)
        ]
        self.first = dict(
            index=0,
            plans=[
                dict(score=-0.01, state=[0, 0, 1], options=[[1, 0.1], [-1, 0.05]]),
                dict(score=-0.4),
            ],
            cost=30,
            delta=-0.2,
            status="failed",
        )

    def test_pivot(self):
        x = dict(
            self.first, plans=[dict(score=v) for v in [0.22, -0.1, -0.12]], status="extended"
        )
        self.assertEqual(pivot(x, "C"), 2)
        self.assertEqual(pivot(x, "D"), 1)
        self.assertIsNone(pivot(x, "B"))
        self.assertIsNone(pivot(dict(x, delta=0), "E"))

    def test_impact(self):
        x = dict(self.first, plans=[dict(score=0.25)])
        self.assertIsNone(pivot(x, "C"))
        self.assertEqual(pivot(x, "D"), 1)
        self.assertIsNone(pivot(dict(x, plans=[]), "D"))

    def test_distinct(self):
        options = alternatives(
            [([0], 1), ([0.48], 0.3), ([0.5], 0.4), ([-0.5], 0.35), ([0.01], 1)], 0
        )
        self.assertEqual(options, [[1, 0.4], [-1, 0.35]])

    def test_full_depth(self):
        plans = [dict(cmd=0, cost=49, score=0.1)] * 2
        with patch("experiments.repair176.independent", side_effect=plans):
            v = rollout(self.p, self.rows, 0, 100, {}, start=[0, 0, 1], keep=1, alt=1)
        self.assertEqual((v["cost"], v["seq"]), (100, [1, 0]))
        self.assertAlmostEqual(v["delta"], 0.25 * self.p.boundary.env.gamma**3 * 0.1)

    def test_second_trial(self):
        with patch(
            "experiments.repair176.rollout",
            side_effect=[
                self.first,
                dict(cost=25, status="extended", delta=-0.1),
                dict(cost=10, status="extended", delta=0.1),
                dict(cost=20),
            ],
        ) as f:
            z = schedule(self.p, self.rows, "E", 3900, {})
        self.assertEqual([x.args[3] for x in f.call_args_list], [100, 70, 45, 35])
        self.assertEqual([x.kwargs["alt"] for x in f.call_args_list[1:3]], [1, -1])
        self.assertEqual((z["best"], z["extra"]), (2, 85))
        self.assertEqual(applied(z)[0]["delta"], 0.1)
        self.assertEqual(z["items"][0]["delta"], -0.2)

    def test_no_credit_for_cut_or_tie(self):
        with patch(
            "experiments.repair176.rollout",
            side_effect=[
                self.first,
                dict(cost=10, status="extended", delta=-0.2),
                dict(cost=60, status="limit", delta=0),
            ],
        ):
            z = schedule(self.p, self.rows[:1], "E", 3900, {})
        self.assertEqual((z["best"], z["extra"]), (0, 100))
        self.assertEqual(applied(z)[0], self.first)
