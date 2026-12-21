import signal
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from benchmarks.hover181 import holm, paired
from benchmarks.hover181_trace import fixed_cloud
from experiments.hover180 import TEST, TRAIN
from experiments.hover181 import CASES, CFG, FINE, decide, stream, width
from experiments.hover181_trace import summarize_visits


class ResourceTest(unittest.TestCase):
    def test_isolation(self):
        self.assertEqual(len(set(CASES).difference(TEST, *TRAIN.values())), 32)
        self.assertEqual([stream(c) for c in CASES], ["a", "b"] * 16)
        self.assertEqual(replace(FINE, max_scales=CFG.max_scales), CFG)

    def test_width(self):
        h = [1, 2, 3]
        H = [9, 2, 8]
        for arm, w in [("fine", h), ("base", h), ("wide", [4, 2, 8]), ("auto", H)]:
            np.testing.assert_array_equal(width(arm, h, H), w)

    def test_half_up(self):
        self.assertEqual(fixed_cloud([(-1,), (0,), (1,), (1,)], [[0], [1], [2]]), (3, 2))

    def test_deadline(self):
        before = signal.getsignal(signal.SIGPROF)
        p = SimpleNamespace(plan=lambda: SimpleNamespace(action=[0]))
        self.assertEqual(decide(None, p, None, None, 0)[3], "cpu")
        self.assertIsNone(decide(None, p, None, None, 1.5)[3])
        self.assertEqual(before, signal.getsignal(signal.SIGPROF))
        self.assertEqual(signal.getitimer(signal.ITIMER_PROF), (0, 0))

    def test_repeated_inputs(self):
        row = SimpleNamespace(prob={(("event", -1), 1): 1.0}, front={}, anchors=set())
        g = SimpleNamespace(
            rows=[[row]], exp=(0,), offset=(0,), points=[(1,)], resolve=lambda i, k: k
        )
        stats = summarize_visits([("grow", object(), g, {0: x}, [0], 1) for x in (1, 1, 0.4)])
        self.assertEqual(
            (stats["nodes"], stats["same_point"], stats["same_law"], stats["same_product"]),
            (3, 2, 2, 1),
        )

    def test_stats(self):
        np.testing.assert_allclose(holm([0.03, 0.01, 0.9, 0.03]), [0.09, 0.04, 0.9, 0.09])
        self.assertEqual(paired([1, -1] * 16), dict(delta=0, lo=0, hi=0))
