import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from benchmarks.hover180_paths import horizon, key
from experiments.hover180 import CFG, FINE, TEST, TRAIN, Hover
from experiments.hover180_run import Exhausted, Meter
from namp.coordinates import FineFrame


class HoverTest(unittest.TestCase):
    def test_isolation(self):
        self.assertEqual(CFG, replace(FINE, max_scales=CFG.max_scales))
        self.assertFalse(set(TEST).intersection(*[set(g) for g in TRAIN.values()]))
        self.assertEqual(len(set(TEST).union(*TRAIN.values())), 40)

    def test_quadratic(self):
        e = Hover(180002)
        self.assertEqual(len(e.s), 12)
        a = e.actions
        self.assertEqual(a.shape, (17, 4))
        x = np.column_stack(
            [np.ones(len(a)), a, *[a[:, i] * a[:, j] for i in range(4) for j in range(i, 4)]]
        )
        self.assertEqual(np.linalg.matrix_rank(x), 15)

    def test_nominal(self):
        e = Hover(180001)
        np.testing.assert_allclose(e.transition(np.zeros(12), np.zeros(4)), 0, atol=1e-12)
        original = e.s.copy()
        p = e.predict(e.s, e.actions[4])
        np.testing.assert_array_equal(original, e.s)
        e.step(e.actions[4])
        np.testing.assert_allclose(e.s[6:9] - p[6:9], e.wind[0])
        np.testing.assert_allclose(e.s[:6], p[:6])
        self.assertEqual(e.event([0, 1.5, 0, 0, 0, 0]), -1)

    def test_meter(self):
        e = Meter(180001)
        e.ceiling = 1
        e.predict(e.s, e.actions[0])
        with self.assertRaises(Exhausted):
            e.predict(e.s, e.actions[0])
        e.step(e.actions[0])
        self.assertEqual(e.steps, 1)
        self.assertEqual(e.calls, 2)

    def test_path(self):
        f = FineFrame([1], [0])
        e = SimpleNamespace(
            s=[0],
            transition=lambda s, a: [s[0] + a[0]],
            steps=0,
            limit=2,
            event=lambda s: 0,
            scales=np.ones(1),
        )
        lo = dict(points=[[0], [-1]], src=[[2], [2]], exp=[0])
        up = dict(points=[[0]], src=[0], root=0, rows=[[0, 1, [[[1], 0, 1]]]], exp=[1])

        def measure():
            return horizon(e, f, [lo, up], [2])

        self.assertEqual(measure()["executed"], 1)
        up["src"] = [1]
        self.assertEqual(measure()["strict"], 0)
        self.assertEqual(measure()["direct"], 1)
        up["src"] = [None]
        self.assertEqual(measure()["direct"], 0)
        up["src"] = [0]
        up["rows"][0][2][0][1] = -1
        self.assertEqual(measure()["strict"], 0)
        self.assertEqual(key(f, [lo, up, dict(exp=[2])], [1]), (1,))
