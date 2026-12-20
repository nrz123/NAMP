"""独立小例检查动态调度、复核范围、预算回退和估值偏差分解。"""

import unittest

import numpy as np

from benchmarks.horizon_paths import CODES
from benchmarks.schedule172_budget import truncate
from benchmarks.schedule172_metrics import margins, measure
from experiments.schedule172 import checked, follow, scores, values


class TestSchedule(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(cmd=c, tail={"seq": [c]}, A=v, q=v + 0.1)
            for c, v in zip(CODES, [0.5, 0.4, 0.3, 0.2, 0.1], strict=True)
        ]

    def choose(self, seq, restricted):
        return int(scores(self.rows, seq, restricted).argmax())

    def simulate(self, room, changes, rng=None):
        def probe(j, cap):
            ok = cap >= 10
            return dict(
                index=j,
                status="extended" if ok else "limit",
                delta=changes[j] if ok else 0,
                cost=min(10, cap),
            )

        return follow(self.rows, self.choose, probe, room, rng)

    def test_chain_and_stop_on_previous_winner(self):
        d = self.simulate(100, [-0.25, -0.2, -0.12, 0, 0])
        self.assertEqual(d["leaders"], [0, 1, 2, 0])
        self.assertEqual(d["stop"], "checked")
        self.assertEqual([z["index"] for z in d["items"]], [0, 1, 2])
        self.assertEqual(sum(z["cost"] for z in d["items"]), 30)
        self.assertEqual(self.simulate(10, [0.1] * 5)["stop"], "checked")

    def test_budget_replay_does_not_peek_at_next_leader(self):
        d = self.simulate(100, [-0.25, -0.2, -0.12, 0, 0])
        log = dict(base=100, D=d, rows=self.rows, choices={"D": 0})
        self.assertEqual(truncate(log, "D", 109), (0, 109, set()))
        self.assertEqual(truncate(log, "D", 110), (-2, 110, {0}))
        self.assertEqual(truncate(log, "D", 129), (2, 129, {0, -2}))
        self.assertEqual(truncate(log, "D", 4000), (0, 130, {0, -2, 2}))

    def test_partial_and_single_only(self):
        d = self.simulate(15, [-0.5] * 5)
        self.assertEqual(d["stop"], "limit")
        self.assertEqual(d["leaders"], [0, 1, 1])
        self.assertEqual(checked(self.rows, d["items"]), {0})
        self.assertEqual(self.choose(d["items"], True), 0)
        self.assertEqual(self.choose(d["items"], False), 1)
        self.assertEqual(sum(z["cost"] for z in d["items"]), 15)
        z = self.simulate(3, [-0.5] * 5)
        self.assertEqual(self.choose(z["items"], True), 0)
        self.assertEqual(self.simulate(0, [-0.5] * 5)["items"], [])

    def test_duplicate_and_no_tail(self):
        self.rows.append(dict(self.rows[0]))
        z = self.simulate(70, [-1] * 5)
        self.assertEqual(len(z["items"]), 5)
        self.assertEqual(len(checked(self.rows, z["items"])), 5)
        self.assertEqual(values(self.rows, z["items"])[5], -0.5)
        self.rows[0]["tail"] = None
        self.assertEqual(self.simulate(60, [0] * 5)["stop"], "closed")

    def test_uniform_replay(self):
        def once():
            return self.simulate(60, [-1] * 5, np.random.default_rng(42))

        data = once()
        self.assertEqual(data, once())
        self.assertEqual(data["items"][0]["index"], 0)
        self.assertEqual(len(data["items"]), len(checked(self.rows, data["items"])))

    def test_relative_error_and_choice(self):
        data = self.simulate(20, [-0.45, -0.4, 0, 0, 0])
        log = dict(
            rows=self.rows,
            base=45,
            choices=dict(A=0, B=2, C=0, D=2),
            fixed=data["items"],
            D=data,
        )
        ref = np.array([0.3, 0.1, -0.2, -0.3, -0.4])
        m = margins(log, ref)
        self.assertEqual(m["worse"], 1)
        self.assertAlmostEqual(m["error_gap"], m["adjusted_gap"] - m["exact_gap"])
        self.assertAlmostEqual(m["outside_error"] - m["reviewed_error"], m["error_gap"])
        b, c = [measure(log, a, ref, [None] * 5) for a in "BC"]
        self.assertEqual((b["outside"], c["outside"], b["harmed"], c["hit"]), (1, 0, 1, 1))
        self.assertEqual(b["paid"], c["paid"])
        self.assertEqual(c["coverage"], 1)
