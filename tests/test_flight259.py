"""Fresh starts, causal route forecasts, signed backup and cache equivalence."""

import signal
import unittest
from collections import Counter

import numpy as np

from benchmarks import flight258
from benchmarks.flight246 import Measured
from benchmarks.flight259 import ARMS, cases, designs
from experiments.flight259 import make
from experiments.hover181 import Deadline, decide
from namp.horizon import Route, roll
from namp.rolling_recovery import Program
from namp.route_risk import SelectiveBudget, conditional_pair
from scenarios.flight255 import DeadlineFlight
from scenarios.flight259 import forecast


class Flight259Tests(unittest.TestCase):
    @unittest.skipUnless(hasattr(signal, "SIGPROF"), "needs profiling timer")
    def test_wrapped_cpu_cut(self):
        class Wrapped:
            def plan(self):
                try:
                    signal.getsignal(signal.SIGPROF)(signal.SIGPROF, None)
                except Deadline as exc:
                    raise ValueError("matrix conversion failed") from exc

        class Invalid:
            def plan(self):
                raise ValueError("invalid input")

        handler = signal.getsignal(signal.SIGPROF)
        self.assertEqual(decide(None, Wrapped(), None, None, 3.0)[3], "cpu")
        self.assertEqual(signal.getsignal(signal.SIGPROF), handler)
        with self.assertRaisesRegex(ValueError, "invalid input"):
            decide(None, Invalid(), None, None, 3.0)
        self.assertEqual(signal.getsignal(signal.SIGPROF), handler)

    def test_strata(self):
        old = {r[2] for i in range(8) for r in flight258.cases(i)}
        rows = []
        for i in range(8):
            for name, _, s, t, arms in cases(i):
                self.assertNotIn(s, old)
                self.assertEqual((s - 1) % 2, i % 2)
                self.assertCountEqual(arms, ARMS)
                rows.append((name, s, t))
        self.assertEqual(len(set(rows)), 960)
        self.assertEqual(set(Counter(s for _, s, _ in rows).values()), {4})

    def test_channels(self):
        q = conditional_pair((0.6, 0.3, 0.85), 2, 0.9)
        self.assertAlmostEqual(q.positive, 0.48 * 0.81)
        self.assertAlmostEqual(q.negative, -0.27 * 0.81)
        self.assertGreater(q.variance, 0)
        with self.assertRaises(ValueError):
            conditional_pair((0.6, 0.6, 0.5), 1, 0.9)
        a, b, c = forecast([1.0] * 20)
        self.assertTrue(0 < a + b <= 1 and c == 1.0)

    def test_physical_graph_and_future_isolation(self):
        results = []
        for arm, draw in (("Route", None), ("R259", None), ("R259", 901535)):
            env = dict(designs())["ar-1"](292102, "forward")
            if draw is not None:
                env.resample_future(draw)
            p = make(env.seed, env, arm, Measured)
            p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
            env.begin()
            d = p.plan()
            self.assertEqual(env.steps, 0)
            self.assertEqual(len(d.passes), 3)
            self.assertTrue(d.credits and all(c.matrix.shape[1] == 15 for c in d.credits))
            audit = p.audit["route"]
            self.assertTrue(audit["root"] and audit["prefix"])
            self.assertTrue(any(x[-1] for x in audit["prefix"]))
            for i, n, h, a, b, c, loss, gain, changes in audit["prefix"]:
                self.assertTrue(i in p.audit["access"][0])
                self.assertTrue(n + h <= env.limit and 0 <= a + b <= 1 and 0 <= c <= 1)
                self.assertLessEqual(loss, 0)
                self.assertGreaterEqual(gain, 0)
                for before, after in changes:
                    self.assertAlmostEqual(after, (before + loss + gain) / 2)
            results.append((audit, d.action, env.calls, p.audit["advance"], p.audit["ready"]))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])

    def test_reuse_before_innovation(self):
        e = dict(designs())["ar+1"](292103, "still")
        g = DeadlineFlight(e)
        g.observe(e.s, None)
        f = Program((0.0,) * 5, 1)
        w = g.paired_wind(e.s, 5, False)
        before = e.calls
        cache = {}
        charges = []
        a, n = roll(e, g, [e.s, e.s], [f, f], w, charge=charges.append, cache=cache)
        b, m = roll(e, g, [e.s, e.s], [f, f], w[::-1], charge=charges.append, cache=cache)
        self.assertGreater(n, 0)
        self.assertEqual(sum(charges), e.calls - before)
        self.assertEqual(m, 0)
        for x, y in zip(a, b[::-1], strict=True):
            np.testing.assert_array_equal(x.state, y.state)
            self.assertEqual(x.event, y.event)
        self.assertFalse(np.array_equal(a[0].state, a[1].state))

    def test_no_pressure_for_dominated_rival(self):
        a, b = [
            Route(None, None, event=1, score=v, first=(v,), gap=0.1, steps=4)
            for v in (2.5, 2.2)
        ]
        for opts, reason in (([a], "solo"), ([a, b], "bound")):
            z = dict(keep=False, calls=0)
            picked = SelectiveBudget(True, 8000).compare(None, None, opts, None, opts, 5, z)
            self.assertIs(picked, a)
            self.assertEqual((z["skip_pressure"], z["calls"]), (reason, 0))
