"""提前时机、可观测预警与反事实分叉。"""

import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.early177_paths import expected, negative
from benchmarks.early177_signals import auc, signal_summary
from experiments.early177 import alarm, pivot, schedule


def sample(values, crash=False):
    return dict(
        seq=[0] * (len(values) + int(crash)),
        status="failed" if crash else "extended",
        delta=-0.2,
        plans=[
            dict(score=v, q=v, fail=0.0, u=0.9, state=[0, 0, i], options=[[-1, 0.1], [1, 0.09]])
            for i, v in enumerate(values, 1)
        ],
        cost=100,
        index=0,
    )


class EarlyTest(unittest.TestCase):
    def test_first_negative(self):
        item = sample([0.05, 0.05, 0.04, 0.04, -0.01, -0.02])
        self.assertEqual(negative(item), 5)
        for k, h in zip("B01234S", [None, 5, 4, 3, 2, 1, 5], strict=True):
            self.assertEqual(pivot(item, k, 0.05), h)
            self.assertEqual(expected(item, k, 0.05), h)

    def test_protect_first(self):
        for item in (sample([-0.1, -0.3]), sample([0.2], True)):
            for k in "1234":
                self.assertEqual(pivot(item, k, 0.1), 1)
        for k in "01234S":
            self.assertIsNone(pivot(sample([], True), k, 0.0))

    def test_terminal_score(self):
        for item in (sample([0.05, 0.02, -0.1]), sample([0.05, 0.02], True)):
            self.assertIsNone(pivot(item, "0", 0.05))
            self.assertEqual(pivot(item, "1", 0.05), 2)
            self.assertEqual(pivot(item, "2", 0.05), 1)

    def test_alarm_before_negative(self):
        item = sample([0.15, 0.12, 0.1, -0.1, -0.1])
        item["plans"][1].update(fail=0.1)
        self.assertEqual(pivot(item, "S", 0.16), 2)
        item["plans"][2]["q"] = -100
        self.assertEqual(pivot(item, "S", 0.16), 2)
        self.assertIsNone(pivot(dict(item, delta=0, status="limit"), "S", 0.16))
        self.assertFalse(alarm(0.09, 0.94, 0.099))
        self.assertTrue(alarm(0.1, 0.4, 0))
        self.assertTrue(alarm(0, 0.95, 0.05))
        self.assertTrue(alarm(0, 0, 0.1))

    def test_exhausted_suffix(self):
        item = sample([0.12, 0.1, -0.01, -0.1])
        rows = [dict(cmd=0, priority=1, A=0.2, q=0.2)]
        with patch(
            "experiments.early177.rollout",
            side_effect=[item, dict(status="limit", delta=0, cost=20)],
        ) as f:
            z = schedule(SimpleNamespace(), rows, "2", 3880, {})
        self.assertEqual((z["best"], z["keep"], z["extra"]), (0, 1, 120))
        self.assertEqual(f.call_args_list[1].kwargs["start"], [0, 0, 1])

    def test_matched_auc(self):
        def row(t, v):
            return dict(case=1, step=t, q=v)

        v = auc(
            [row(1, 2), row(2, 0)], [row(1, 1), row(2, 0)], "q", [1], np.ones((4, 1)), "step"
        )
        self.assertEqual(v, (0.625, 0.75, 0.75, 0.75))

    def test_exclude_current_and_censored(self):
        out = defaultdict(list)
        for t, lead in [(2, 1), (3, 0), (4, None), (24, None)]:
            out["signals"].append(
                dict(step=t, case=1, lead=lead, u=1.0, fail=0.0, drop=0.01, joint=0, negative=0)
            )
        signal_summary(out, [1])
        z = next(
            r
            for r in out["warning"]
            if r["source"] == "signals" and r["horizon"] == 1 and r["signal"] == "u"
        )
        self.assertEqual((z["positives"], z["negatives"], z["tp"], z["fp"]), (1, 1, 1, 1))
