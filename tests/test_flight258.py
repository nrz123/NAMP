"""Fresh starts, real segment states and protected switching."""

from collections import Counter
from unittest import TestCase
from unittest.mock import patch

from benchmarks import flight257
from benchmarks.flight246 import Measured
from benchmarks.flight258 import ARMS, cases, designs
from experiments.flight258 import make
from namp.graph import DEAD, FAIL, GOAL, move
from namp.guarded_review import GuardedBudget, RollingBudget, branch_law
from namp.horizon import Route
from namp.rolling_recovery import Program


class Flight258Test(TestCase):
    def test_strata(self):
        old = {r[2] for i in range(8) for r in flight257.cases(i)}
        rows = []
        for i in range(8):
            for name, _, s, t, arms in cases(i):
                self.assertNotIn(s, old)
                self.assertEqual((s - 1) % 2, i % 2)
                self.assertCountEqual(arms, ARMS)
                rows.append((name, s, t))
        self.assertEqual(len(set(rows)), 960)
        self.assertEqual(set(Counter(s for _, s, _ in rows).values()), {4})

    def test_coincident_signed_edges_and_duration(self):
        edge = (move((0,), (1,)), 3)
        self.assertEqual(branch_law(edge, [edge, edge]), {edge: 1.0})
        for label in (DEAD, FAIL, GOAL):
            law = branch_law(edge, [edge, (label, 1)])
            self.assertEqual(law, {edge: 0.75, (label, 1): 0.25})
        with self.assertRaises(ValueError):
            branch_law(edge, [edge])

    def test_physical_graph_and_future_isolation(self):
        results = []
        for arm, draw in (("Trust", None), ("R258", None), ("R258", 912345)):
            e = dict(designs())["ar-1"](292102, "forward")
            if draw is not None:
                e.resample_future(draw)
            p = make(e.seed, e, arm, Measured)
            p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
            e.begin()
            d = p.plan()
            self.assertEqual(e.steps, 0)
            self.assertEqual(len(d.passes), 3)
            self.assertTrue(d.credits and all(c.matrix.shape[1] == 15 for c in d.credits))
            c = p.audit["corridor"]
            self.assertTrue(c["enabled"] and c["paths"] and c["checks"])
            for _, a, b, calls, checks in c["checks"]:
                self.assertEqual(len(checks), 2)
                self.assertLessEqual(calls, 2 * (b - a) - 1)
                self.assertTrue(all(0 < x[1] <= b - a for x in checks))
            self.assertLessEqual(e.calls - e.start_calls, e.call_budget)
            results.append((c, d.action, e.calls, p.audit["advance"], p.audit["ready"]))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])

    def test_new_routes_only_on_unavoidable_deadline(self):
        original = Program((0.0,) * 6, 2)
        for event, steps, gap, extra in ((1, 5, 0.11, 0), (0, 6, 0.3, 0), (1, 6, 0.3, 1)):
            path = Route(original, None, event=event, steps=steps, gap=gap)
            triggered = []
            z = dict(calls=0)
            RollingBudget(True, 8000).probe(
                [path], lambda p: triggered.append(list(p)), z, 6, 0.4
            )
            self.assertEqual(len(triggered), extra)

    def test_protect_incumbent_without_blocking_a_faster_safe_route(self):
        budget = GuardedBudget(True, 8000)
        old = Route(None, None, first=(1,), event=1, score=2.15, gap=0.25, steps=4)
        new = Route(None, None, first=(2,), event=1, score=2.17, gap=0.26, steps=4)
        for n in (4, 3):
            new.steps = n
            z = dict(calls=0, keep=False)
            with patch(
                "namp.guarded_review.pressure",
                return_value=(0, dict(calls=7, scores=[2.19, 2.17])),
            ):
                choice = budget.compare(None, None, [old, new], object(), [new, old], 6, z)
            self.assertEqual(z["calls"], 7)
            self.assertIs(choice, old if n == 4 else new)
            self.assertEqual(z["dispute"]["veto"], n == 4)

    def test_no_optional_test_with_insufficient_reserve(self):
        budget = GuardedBudget(True, 299)
        old = Route(None, None, event=1, first=(1,), score=2.2, steps=4, gap=0.25)
        new = Route(None, None, event=1, first=(2,), score=2.25, steps=4, gap=0.28)
        pick = budget.compare(None, None, [old, new], object(), [new, old], 6, dict(keep=False))
        self.assertIs(pick, new)
