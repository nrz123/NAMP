import unittest
from dataclasses import replace

from experiments import flight216, flight217
from experiments.flight216_run import Audit
from experiments.flight_training import CAP, LIMIT


class BudgetStudy(unittest.TestCase):
    def test_isolation(self):
        self.assertEqual((CAP, LIMIT), (4000, 1.5))
        self.assertEqual(flight217.SOURCE, flight216.ROOT / "fixed")
        self.assertFalse(set(flight216.TEST) & set(flight217.TEST))
        self.assertEqual(flight217.config("10"), flight216.config("fixed"))
        self.assertGreater(flight217.config("open").budget_cap, CAP + 1)
        for arm in flight217.ARMS:
            cfg = flight217.config(arm)
            self.assertEqual(replace(cfg, budget_cap=10), flight216.config("fixed"))
            self.assertEqual(flight217.flags(arm), flight216.flags("fixed"))

    def test_more_nodes(self):
        counts = []
        for arm in ("10", "20"):
            p = flight217.make(217201, "forward", arm, Audit)
            p.trace_rows = []
            self.assertTrue(p.filter_self_loops and p.prioritize_inherited and p.limit_by_span)
            self.assertEqual(p.soft_policy, flight216.POLICIES["fixed"])
            p.plan()
            counts.append(p.trace_rows[0][0]["nodes"])
        self.assertEqual(counts, [10, 20])
