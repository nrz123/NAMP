"""Score masks, layer-wise aggregation, stopping mass, matched controls."""

import unittest
from types import SimpleNamespace

import numpy as np

from experiments import flight217, flight218
from experiments.flight216_run import Audit
from namp.diffusion import ForwardChain
from namp.filtered import FilteredPolicy, prune_arrivals
from namp.graph import FAIL, GOAL, PRUNED
from namp.propagation import Frontier
from namp.soft_policy import SoftPolicy


class FilterTest(unittest.TestCase):
    def test_mask(self):
        z = np.array([[0.0, -0.1, -0.100001, -np.inf], [-1, -1, -1, -2]])
        w = FilteredPolicy(gap=0.1, top_k=2).weights(z, 0)
        np.testing.assert_array_equal(w[:, 2:], 0)
        self.assertGreater(w[0, 1], 0)
        np.testing.assert_allclose(w.sum(axis=1), 1)
        np.testing.assert_allclose(w[1], [0.5, 0.5, 0, 0])
        np.testing.assert_array_equal(
            FilteredPolicy().weights(z, 1), SoftPolicy().weights(z, 1)
        )
        for kw in [dict(gap=-1), dict(arrival=1)]:
            with self.assertRaises(ValueError):
                FilteredPolicy(**kw)

    def test_column_pruning(self):
        # Same target with two 1.5% contributions must survive.
        chain = ForwardChain(0)
        chain.mass = {0: 0.5, 1: 0.5}
        chain.arrivals = {0: 0.5, 1: 0.5}

        def transitions(i, j):
            return [
                (("unknown", 9), 0.03, {100 + i: 0.03}, None),
                (("unknown", 10 + i), 0.04, {200 + i: 0.04}, None),
                (("known", 3 + i), 0.03, None, None),
                (GOAL, 0.005, None, 42),
                (FAIL, 0.005, None, None),
                (("known", 2), 0.89, None, None),
            ]

        graph = SimpleNamespace(transitions=transitions, forward_row=lambda i, j: None)
        layer = Frontier(graph, chain, [0, 0])
        prune_arrivals(layer, chain, 0.025)
        arrivals, witnesses = layer.admissions()
        self.assertEqual(dict(arrivals), {9: 0.03})
        self.assertEqual(dict(witnesses[9]), {100: 0.015, 101: 0.015})
        layer.propagate(chain, {9: 5})
        self.assertAlmostEqual(chain.events[PRUNED], 0.07)
        self.assertEqual(chain.events[GOAL], 0.005)
        self.assertEqual(chain.events[FAIL], 0.005)
        self.assertEqual(chain.anchors, {42})
        self.assertEqual(chain.mass, {2: 0.89, 5: 0.03})
        self.assertEqual(set(chain.front), {100, 101})
        chain._check_mass()
        self.assertLess(chain.mass_error, 1e-12)

    def test_planner(self):
        self.assertEqual(flight218.SOURCE, flight217.ROOT / "20")
        self.assertFalse(set(flight218.TEST) & set(flight217.TEST))
        for a in flight218.ARMS:
            p = flight218.make(218201, "forward", a, Audit)
            self.assertEqual(p.c, flight217.config("20"))
            p.trace_rows = []
            p.plan()
            for r in p.trace_rows[0]:
                self.assertLess(r["error"], 1e-9)
                self.assertLessEqual(r["nodes"], 20)
                if a in "DE":
                    self.assertLessEqual(np.count_nonzero(r["weights"]), 3)
                if not r["free"]:
                    self.assertEqual(np.count_nonzero(r["weights"]), 1)
