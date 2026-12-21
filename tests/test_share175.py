"""份额边界、调度因果性和截断分类。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.share175_metrics import limits, negative_layer, retention
from experiments.share175 import Meter, adaptive, quota, schedule, update


class ShareTest(unittest.TestCase):
    def setUp(self):
        env = Meter(175100)
        env.s[:] = 0
        self.p = SimpleNamespace(boundary=SimpleNamespace(env=env))
        self.rows = [
            dict(cmd=i, tail=dict(seq=[i] * 4, mass=0.25), priority=2 - i, A=0.8)
            for i in (0, 1)
        ]

    def test_rounding(self):
        for room in range(4001):
            for pct in (50, 70, 85):
                q = quota(room, pct)
                self.assertEqual(room - q, room * (100 - pct) // 100)
                self.assertLessEqual(q, room)
                self.assertGreaterEqual(q, 0)

    def test_direction(self):
        def share(p, *xs):
            return update(p, [dict(score=x) for x in xs])

        self.assertEqual(share(50, 0.1), 50)
        self.assertEqual(share(50, 0.1, 0.1), 50)
        self.assertEqual(share(50, 0.2, 0.1), 70)
        self.assertEqual(share(50, -0.01), 85)
        self.assertEqual(share(85, -0.01, 0.5), 85)
        self.assertEqual(share(70, 0.2, 0), 70)

    def test_no_transfer(self):
        with patch("experiments.share175.rethink", return_value=dict(cost=10)) as f:
            for a, rooms in [
                ("B", [101, 91]),
                ("C", [51, 50]),
                ("D", [71, 30]),
                ("E", [86, 15]),
            ]:
                f.reset_mock()
                z = schedule(self.p, self.rows, a, 3899, {})
                self.assertEqual([x.args[3] for x in f.call_args_list], rooms)
                self.assertEqual(z["extra"], 20)
            f.reset_mock()
            schedule(self.p, self.rows[:1], "F", 3899, {})
            self.assertEqual([x.args[3] for x in f.call_args_list], [101])

    def test_adaptive_handoff(self):
        plans = [dict(cmd=0, cost=99, score=v) for v in (0.3, 0.2, -0.01, -0.3)]
        with patch("experiments.share175.independent", side_effect=plans) as f:
            item, share, changes = adaptive(self.p, self.rows, 0, 500, {})
        self.assertEqual([x.args[2] for x in f.call_args_list], [249, 149, 149, 124])
        self.assertEqual((share, changes), (85, [[2, 200, 70], [3, 300, 85]]))
        self.assertEqual(item["cost"], 400)
        self.assertEqual(item["status"], "extended")
        self.assertLess(item["delta"], 0)
        z = dict(items=[item, {}], share=share, raises=changes, stop="split")
        self.assertEqual(limits("F", z, 500, self.rows), [425, 75])
        item["plans"][1]["cost"] = 150
        with self.assertRaises(AssertionError):
            limits("F", z, 500, self.rows)

    def test_last_score_does_not_raise(self):
        plans = [dict(cmd=0, cost=49, score=v) for v in (0.1, 0.1, 0.1, -0.6)]
        with patch("experiments.share175.independent", side_effect=plans):
            item, share, changes = adaptive(self.p, self.rows, 0, 400, {})
        self.assertEqual((share, changes), (50, []))
        self.assertLess(item["delta"], 0)
        self.assertEqual(negative_layer(item), 4)

    def test_negative_interrupted(self):
        with patch(
            "experiments.share175.independent",
            side_effect=[dict(cmd=0, cost=99, score=-0.2), None],
        ):
            item, share, _ = adaptive(self.p, self.rows, 0, 300, {})
        self.assertEqual(
            (item["cost"], item["status"], item["delta"], share), (255, "limit", 0, 85)
        )
        self.assertEqual(negative_layer(item), 1)
        for seen, expected in [(1, "seen_cut"), (0, "not_seen")]:
            self.assertEqual(
                retention(dict(negative=0, first=0, seen_cut=seen), dict(negative=1)), expected
            )

    def test_empty_room_and_absorption(self):
        item, _, _ = adaptive(self.p, self.rows, 0, 0, {})
        self.assertEqual((item["cost"], item["seq"]), (0, []))
        self.p.boundary.env.s[:] = [12, 4, 0]
        item, share, _ = adaptive(self.p, self.rows, 0, 100, {})
        self.assertEqual((item["cost"], item["status"], share), (1, "failed", 50))
        self.assertEqual(negative_layer(item), 1)


class DiagnosticsTest(unittest.TestCase):
    def test_stratified_pairs(self):
        from benchmarks.share175_history import contrast

        x = dict(success=1, per_step=10)
        y = dict(success=0, per_step=20)
        z = contrast(
            [{(31, g): dict(A=y, B=x) for g in "ab"}, {(32, g): dict(A=x, B=y) for g in "ab"}],
            "B",
            "A",
        )
        self.assertEqual((z["n"], z["left"], z["right"], z["p"]), (4, 2, 2, 1.0))
        self.assertEqual((z["lo"], z["hi"], z["left_cost"]), (0, 0, 15))

    def test_share_mixture(self):
        from benchmarks.share175_effects import mixture

        def data(share, hit):
            return dict(
                eligible="2",
                share=str(share),
                hit=hit,
                regret=1 - hit,
                safe=1,
                negative=0,
                first=1,
                second=1,
                pair=1,
                paid=400,
            )

        groups = {
            ("1", "a", t): dict(
                C=data(50, t), D=data(70, 0), E=data(85, 1 - t), F=data(50 if t else 85, 1)
            )
            for t in (0, 1)
        }
        hit = mixture(groups, [1])[0]
        self.assertEqual((hit["trend"], hit["mixed"], hit["d"]), (1, 0.5, 0.5))
