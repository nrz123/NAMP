"""独立检查截断份额、优先次序、重复档和续推的预算边界。"""

import unittest
from types import SimpleNamespace

import numpy as np

from benchmarks.horizon_paths import ENV, advance
from benchmarks.tail_audit import inspect_probe
from experiments.tail_audit import CAP, TailMemory, eligible, extend, merge, rules, scores
from scenarios.shocks import Buffer


class TailTest(unittest.TestCase):
    def test_trace_history(self):
        mem = TailMemory()
        mem.sim = SimpleNamespace(env=ENV, _states=[(0, 0, 3), (0, 1, 4)])
        edge = (("delta", (0, 1, 1)), 1)
        law = {edge: 1.0}
        row = SimpleNamespace(
            prob=law, validation=law, front={edge: {1: 1}}, cost=0, rewards={}, action=[0.5]
        )
        g = SimpleNamespace(
            rows=[[row]],
            groups=[[0]],
            dead=lambda i: False,
            resolve=lambda i, lab: ("unknown", (1,)),
        )
        v, paths = mem.follow(g, 0, 0)
        self.assertEqual(paths, {((1,), (0, 1, 4)): 1})
        self.assertEqual((v[3], v[6]), (1, 1))
        mem.tab[(1,)] = np.array([0, 0, 0, 0.25, 0.75, 0, 1.5])
        mem.paths[(1,)] = {((2,), (1, 3, 5)): 0.25}
        v, p = mem.follow(g, 0, 0)
        self.assertEqual((v[3], v[6]), (0.25, 2.5))
        self.assertEqual(sum(merge(paths, p, 0.5).values()), 0.625)
        self.assertIn(((1, 2), (1, 3, 5)), p)

    def test_priority_and_scores(self):
        self.assertEqual(rules(1, 0.8, 1, 0, 2)["B"], 0.8)
        self.assertEqual(rules(-0.2, -0.3, 1, 1, 3)["C"], -0.3)
        self.assertEqual(rules(1, 0.8, 3, 1, 3)["priority"], 0)
        rows = [
            dict(cmd=c, tail=t, **rules(1, v, 1, 0.5, 2))
            for c, t, v in [(1, 0, 0.1), (1, 0, 0.4), (1, 1, 0.3), (2, 0, -0.1)]
        ]
        self.assertEqual(eligible(rows), [1])
        np.testing.assert_allclose(
            scores(rows, "D", dict(index=1, delta=-0.2)), [-0.1, 0.2, 0.3, -0.1]
        )
        self.assertEqual(scores(rows, "A"), [0.1, 0.4, 0.3, -0.1])

    def test_continuation_does_not_change_live_state(self):
        env = Buffer(170101)
        p = SimpleNamespace(boundary=SimpleNamespace(env=env))
        s = tuple(env.s)
        tail = dict(seq=[0], leaf=list(advance(s, 0)), mass=1.0)
        rows = [dict(tail=tail)]
        z = extend(p, rows, 0, 3)
        self.assertEqual(z["status"], "limit")
        inspect_probe(z, s, rows, CAP - 3, 0)
        tail["leaf"][0] += 1
        z = extend(p, rows, 0, 30)
        self.assertEqual(z["status"], "mismatch")
        inspect_probe(z, s, rows, CAP - 30, 0)
        self.assertEqual(env.calls, 0)
        self.assertEqual(tuple(env.s), s)
