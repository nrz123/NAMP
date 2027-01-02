"""Regression tests for observed-route extension and causal search allocation."""

from collections import Counter
from unittest import TestCase

from benchmarks import flight256
from benchmarks.flight246 import Measured
from benchmarks.flight257 import ARMS, cases, designs
from experiments.flight257 import make
from namp.distant_review import Allocation, alert, corrections
from namp.horizon import Route
from namp.rolling_recovery import Program


class Flight257Test(TestCase):
    def test_strata(self):
        old = {r[2] for i in range(8) for r in flight256.cases(i)}
        rows = []
        for i in range(8):
            for name, _, s, t, arms in cases(i):
                self.assertNotIn(s, old)
                self.assertEqual((s - 1) % 2, i % 2)
                self.assertCountEqual(arms, ARMS)
                rows.append((name, s, t))
        self.assertEqual(len(set(rows)), 960)
        self.assertEqual(set(Counter(s for _, s, _ in rows).values()), {4})

    def test_predicted_failure_is_distinct_from_current_miss(self):
        plan = Program((0.0,) * 6, 2)
        route = Route(plan, None, event=1, gap=0.22, steps=5)
        self.assertEqual(alert(route, 6), "clear")
        route.gap = 0.219
        self.assertEqual(alert(route, 6), "gap")
        route.steps = 6
        self.assertEqual(alert(route, 6), "deadline")
        route.event = -1
        self.assertEqual(alert(route, 6), "empty")
        self.assertTrue(
            all(x.remaining == 6 and x.lateral[-1] == 0 for x in corrections(route, 6, 1.9))
        )

    def test_protect_reserve(self):
        route = Route(Program((0.0,) * 6, 2), None, event=1, gap=0.11, steps=5)
        for enabled, room, deadline in (
            (True, 299, None),
            (False, 512, None),
            (True, 512, -1.0),
        ):
            record = dict(calls=0)
            Allocation(enabled, room, deadline).probe([route], self.fail, record, 6, 1.0)
            self.assertEqual(record["early"]["checks"], 0)
            self.assertEqual(record["early"]["reason"], "gap")

    def test_measured_long_graph_and_unknown_wind(self):
        logs = []
        for arm, wind in (("Span", None), ("R257", None), ("R257", 9876)):
            e = dict(designs())["ar-1"](292113, "forward")
            if wind:
                e.resample_future(wind)
            p = make(e.seed, e, arm, Measured)
            p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
            e.begin()
            d = p.plan()
            self.assertEqual(e.steps, 0)
            self.assertEqual(len(d.passes), 3)
            self.assertTrue(d.credits and all(c.matrix.shape[1] == 15 for c in d.credits))
            c = p.audit["corridor"]
            self.assertTrue(c["enabled"] and c["paths"])
            self.assertTrue(
                all(b >= a + 2 and length >= 0.18 for _, a, b, length in c["paths"])
            )
            self.assertGreaterEqual(max(x[0] for x in p.coarse), 3)
            self.assertGreater(p.span2, 1.0)
            self.assertLessEqual(e.calls - e.start_calls, e.call_budget)
            logs.append((c, d.action, e.calls, p.audit["advance"], p.audit["ready"]))
        self.assertEqual(logs[0], logs[1])
        self.assertEqual(logs[1], logs[2])

    def test_graph_does_not_replace_repair_ledger(self):
        env = dict(designs())["gust-1"](334103, "forward")
        p = make(env.seed, env, "Span", Measured)
        p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
        env.begin()
        d = p.plan()
        self.assertTrue(d.passes)
        for _ in range(8):
            p.execute(d)
            if env.event(env.s):
                break
            env.begin()
            d = p.plan()
            self.assertTrue(d.passes or "screen" in d.verification)

    def test_deadline_signal_cannot_mask_unrelated_errors(self):
        import signal
        from types import SimpleNamespace

        from experiments.hover181 import Deadline, decide

        def translated(message):
            try:
                signal.raise_signal(signal.SIGPROF)
            except Deadline:
                raise TypeError(message) from None

        def fail():
            raise TypeError("Cannot compare structured arrays")

        before = signal.getsignal(signal.SIGPROF)
        p = SimpleNamespace(plan=lambda: translated("Cannot compare structured arrays"))
        self.assertEqual(decide(None, p, None, None, 1.0)[3], "cpu")
        for f in (fail, lambda: translated("unexpected")):
            with self.assertRaises(TypeError):
                decide(None, SimpleNamespace(plan=f), None, None, 1.0)
        self.assertEqual(signal.getsignal(signal.SIGPROF), before)
        self.assertEqual(signal.getitimer(signal.ITIMER_PROF), (0, 0))
